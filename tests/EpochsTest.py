# Execute from the project root:
# $ python -m unittest tests.EpochsTest -v

import io
import os
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
from ete3 import Tree

from pastml.annotation import ForestStats
from pastml.epochs import get_epoch_dates, check_dates, insert_epoch_cuts, remove_epoch_cuts, EpochsType, \
    MIN_EPOCH_FREQUENCY
from pastml.acr import calculate_epoch_observed_freqs, acr, pastml_pipeline
from pastml import get_personalized_feature_name
from pastml.ml import get_bottom_up_loglikelihood, initialize_allowed_states, optimize_likelihood_params, \
    optimise_likelihood, calculate_top_down_likelihood, calculate_marginal_likelihoods, \
    convert_likelihoods_to_probabilities, ml_acr, ALLOWED_STATES, MARGINAL_PROBABILITIES, \
    RESTRICTED_LOG_LIKELIHOOD_FORMAT_STR, JOINT, MAP, MPPA
from pastml.models.EFTModel import EFTModel
from pastml.models.EpochModel import EpochModel
from pastml.models.F81Model import F81Model
from pastml.models.HKYModel import HKYModel, HKY_STATES
from pastml.tree import annotate_dates, read_forest, DATE, EPOCH, EPOCH_DATE, IS_EPOCH_CUT


def make_tree(nwk, root_date=0.):
    tree = Tree(nwk, format=1)
    annotate_dates([tree], [root_date])
    return tree


def make_random_forest(n_trees, rng):
    forest = []
    for t in range(n_trees):
        tree = Tree()
        tree.populate(rng.randint(2, 30), random_branches=True)
        for i, node in enumerate(tree.traverse('preorder')):
            node.name = '{}_{}'.format(t, i)
        forest.append(tree)
    annotate_dates(forest, [rng.uniform(0, 1) for _ in forest])
    return forest


def describe(forest):
    """Topology, names, branch lengths and dates of the forest, in preorder (keeps the order of the children)."""
    return [(n.name, n.dist, getattr(n, DATE), [c.name for c in n.children])
            for tree in forest for n in tree.traverse('preorder')]


def cuts(forest):
    return [n for tree in forest for n in tree.traverse() if getattr(n, IS_EPOCH_CUT, False)]


class EpochCutsTest(unittest.TestCase):

    def assertSameForest(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for (name1, dist1, date1, children1), (name2, dist2, date2, children2) in zip(expected, actual):
            self.assertEqual(name1, name2)
            self.assertEqual(children1, children2)
            self.assertAlmostEqual(dist1, dist2, places=9)
            self.assertAlmostEqual(date1, date2, places=9)

    def assertConsistentCuts(self, forest, epoch_dates):
        for tree in forest:
            for node in tree.iter_descendants():
                parent = node.up
                # dates are consistent with the branch lengths (exact for the original trees made here)
                self.assertAlmostEqual(getattr(parent, DATE) + node.dist, getattr(node, DATE), places=9,
                                       msg=node.name)
                # from the root to the tips, the epoch never decreases, and grows by at most one per branch
                self.assertIn(getattr(node, EPOCH) - getattr(parent, EPOCH), (0, 1),
                              msg='{}: {} -> {}'.format(node.name, getattr(parent, EPOCH), getattr(node, EPOCH)))
                # no branch crosses a boundary
                d_parent = getattr(parent, EPOCH_DATE, getattr(parent, DATE))
                d_node = getattr(node, EPOCH_DATE, getattr(node, DATE))
                self.assertFalse(any(d_parent < e < d_node for e in epoch_dates), msg=node.name)
        for cut in cuts(forest):
            self.assertEqual(1, len(cut.children))
            self.assertEqual(epoch_dates[getattr(cut, EPOCH)], getattr(cut, DATE))
            self.assertEqual(getattr(cut, DATE), getattr(cut, EPOCH_DATE))
        names = [n.name for tree in forest for n in tree.traverse()]
        self.assertEqual(len(names), len(set(names)), msg='Node names are not unique')

    def test_two_cuts_on_one_branch(self):
        tree = make_tree('(A:10,B:1)r;')
        insert_epoch_cuts([tree], [3., 6.], tolerance_frac=0)
        a = tree & 'A'
        path = [a, a.up, a.up.up]
        self.assertEqual([4., 3., 3.], [round(n.dist, 9) for n in path])
        self.assertEqual([2, 1, 0], [getattr(n, EPOCH) for n in path])
        self.assertEqual([False, True, True], [getattr(n, IS_EPOCH_CUT, False) for n in path])
        self.assertEqual(tree, a.up.up.up)
        # B (date 1) is before the first boundary: no cut
        self.assertEqual(tree, (tree & 'B').up)
        self.assertEqual(0, getattr(tree & 'B', EPOCH))
        self.assertEqual(0, getattr(tree, EPOCH))

    def test_cuts_keep_the_order_of_the_children(self):
        tree = make_tree('(A:10,B:1,C:10)r;')
        insert_epoch_cuts([tree], [5.], tolerance_frac=0)
        self.assertEqual(['A', 'B', 'C'], [c.get_leaf_names()[0] for c in tree.children])

    def test_boundary_on_a_node(self):
        # n is dated 5, exactly on the boundary: no cut, the branch above n is in the epoch 0, those below in 1
        tree = make_tree('((A:5,B:6)n:5,C:2)r;')
        insert_epoch_cuts([tree], [5.], tolerance_frac=0)
        self.assertEqual([], cuts([tree]))
        self.assertEqual(0, getattr(tree & 'n', EPOCH))
        self.assertEqual(1, getattr(tree & 'A', EPOCH))
        self.assertEqual(1, getattr(tree & 'B', EPOCH))
        self.assertEqual(0, getattr(tree & 'C', EPOCH))

    def test_snapping(self):
        # n is dated 5.1, the boundary is 5, the tree spans 0 to 15
        nwk = '((A:5,B:6)n:5.1,C:15)r;'
        # tolerance 1% = 0.15 > 0.1: n is moved onto the boundary, only C's branch is cut
        tree = make_tree(nwk)
        insert_epoch_cuts([tree], [5.], tolerance_frac=0.01)
        self.assertEqual(5., getattr(tree & 'n', EPOCH_DATE))
        self.assertEqual(0, getattr(tree & 'n', EPOCH))
        self.assertEqual(['C'], [c.children[0].name for c in cuts([tree])])
        # no tolerance: n's branch is cut as well
        tree = make_tree(nwk)
        insert_epoch_cuts([tree], [5.], tolerance_frac=0)
        self.assertFalse(hasattr(tree & 'n', EPOCH_DATE))
        self.assertEqual(1, getattr(tree & 'n', EPOCH))
        self.assertEqual(['n', 'C'], [c.children[0].name for c in cuts([tree])])

    def test_root_on_a_boundary(self):
        # the second root is dated 5, exactly on the boundary: it is in the epoch of its branches (1)
        forest = [make_tree('(A:10,B:1)r1;', 0.), make_tree('(C:3,D:4)r2;', 5.)]
        insert_epoch_cuts(forest, [5.], tolerance_frac=0)
        self.assertEqual(0, getattr(forest[0], EPOCH))
        self.assertEqual(1, getattr(forest[1], EPOCH))
        self.assertEqual(1, getattr(forest[1] & 'C', EPOCH))
        self.assertEqual(1, len(cuts(forest)))

    def test_root_and_child_on_the_same_boundary(self):
        # boundary 2019, root 2018.99, n 2019.01, tips up to 2029: with 1% tolerance (0.1)
        # both are moved onto the boundary, and the branch between them is in the root's epoch (1)
        tree = make_tree('((A:5,B:10)n:0.02,C:9)r;', 2018.99)
        insert_epoch_cuts([tree], [2019.], tolerance_frac=0.01)
        self.assertEqual(2019., getattr(tree, EPOCH_DATE))
        self.assertEqual(2019., getattr(tree & 'n', EPOCH_DATE))
        self.assertEqual(1, getattr(tree, EPOCH))
        self.assertEqual(1, getattr(tree & 'n', EPOCH))
        self.assertEqual([], cuts([tree]))

    def test_round_trip_one_tree(self):
        tree = make_tree('((A:5,B:6)n:5,(C:2,D:0.5)m:3)r;')
        before = describe([tree])
        insert_epoch_cuts([tree], [2., 7., 9.], tolerance_frac=0)
        # r->n crosses 2, n->A and n->B cross 7 and 9, r->m crosses 2
        self.assertEqual(6, len(cuts([tree])))
        remove_epoch_cuts([tree])
        self.assertSameForest(before, describe([tree]))

    def test_round_trip_forest(self):
        forest = [make_tree('((A:5,B:6)n:5,C:2)r1;', 0.), make_tree('(D:3,(E:1,F:2)m:2)r2;', 4.)]
        before = describe(forest)
        insert_epoch_cuts(forest, [3., 6.5], tolerance_frac=0)
        self.assertConsistentCuts(forest, [3., 6.5])
        remove_epoch_cuts(forest)
        self.assertSameForest(before, describe(forest))

    def test_remove_cleans_the_features(self):
        tree = make_tree('((A:5,B:6)n:5.1,C:15)r;')
        insert_epoch_cuts([tree], [5.], tolerance_frac=0.01)
        remove_epoch_cuts([tree])
        for node in tree.traverse():
            for feature in (EPOCH, EPOCH_DATE, IS_EPOCH_CUT):
                self.assertFalse(hasattr(node, feature), msg='{} has {}'.format(node.name, feature))

    def test_remove_keeps_original_nodes_with_one_child(self):
        # n has one child in the input tree: it is not an epoch cut and must stay
        tree = make_tree('((A:5)n:5,C:2)r;')
        before = describe([tree])
        insert_epoch_cuts([tree], [3., 7.], tolerance_frac=0)
        remove_epoch_cuts([tree])
        self.assertSameForest(before, describe([tree]))

    def test_random_forests(self):
        # ete3 populate uses the global random generator
        random.seed(17)
        rng = random.Random(17)
        for i in range(100):
            forest = make_random_forest(rng.randint(1, 3), rng)
            t_min = min(getattr(tree, DATE) for tree in forest)
            t_max = max(getattr(tip, DATE) for tree in forest for tip in tree)
            epoch_dates = sorted(rng.uniform(t_min, t_max) for _ in range(rng.randint(1, 4)))
            if rng.random() < 0.3:
                # a boundary exactly on a node (possibly a root)
                node = rng.choice([n for tree in forest for n in tree.traverse()])
                epoch_dates = sorted(set(epoch_dates) | {getattr(node, DATE)})
            tolerance_frac = rng.choice([0, 0.01, 0.05])

            before = describe(forest)
            insert_epoch_cuts(forest, epoch_dates, tolerance_frac=tolerance_frac)
            with self.subTest(case=i, epoch_dates=epoch_dates, tolerance_frac=tolerance_frac):
                self.assertConsistentCuts(forest, epoch_dates)
                remove_epoch_cuts(forest)
                self.assertSameForest(before, describe(forest))


class EpochDatesTest(unittest.TestCase):

    def setUp(self):
        # the oldest root is dated 2000, the latest tip 2010
        self.forest = [make_tree('(A:10,B:1)r1;', 2000.), make_tree('(C:3,D:4)r2;', 2004.)]

    def test_epoch_types(self):
        self.assertEqual([2003., 2005.], get_epoch_dates(self.forest, [2003., 2005.], EpochsType.EPOCHS_DATE))
        # since_root and relative are counted from the oldest root, for all the trees
        self.assertEqual([2003., 2005.], get_epoch_dates(self.forest, [3., 5.], EpochsType.EPOCHS_SINCE_ROOT))
        self.assertEqual([2003., 2005.], get_epoch_dates(self.forest, [.3, .5], EpochsType.EPOCHS_RELATIVE))

    def test_boundary_outside_the_time_span(self):
        for epochs in ([1999.], [2000.], [2010.], [2003., 2011.]):
            with self.subTest(epochs=epochs):
                self.assertRaises(ValueError, get_epoch_dates, self.forest, epochs)

    def test_boundaries_too_close(self):
        # the minimal gap is 1% of the time span, i.e. 0.1 here
        for epochs in ([2000.05], [2009.95], [2003., 2003.05]):
            with self.subTest(epochs=epochs):
                self.assertRaises(ValueError, get_epoch_dates, self.forest, epochs)

    def test_inconsistent_dates(self):
        tree = make_tree('(A:10,B:1)r;')
        (tree & 'A').add_feature(DATE, 12.)
        self.assertRaises(ValueError, check_dates, [tree], 0.1)


CHARACTER = 'state'


class EpochModelTest(unittest.TestCase):

    def setUp(self):
        random.seed(7)
        np.random.seed(7)
        tree = Tree()
        tree.populate(40, random_branches=True)
        for i, node in enumerate(tree.traverse('preorder')):
            node.name = 'n{}'.format(i)
        self.nwk = tree.write(format=1, format_root_node=True)
        self.tip2state = {tip.name: random.choice(HKY_STATES) for tip in tree}

    def make_forest(self):
        """The same annotated dated tree each time, as a forest (dates from 0)."""
        tree = make_tree(self.nwk)
        for tip in tree:
            tip.add_feature(CHARACTER, {self.tip2state[tip.name]})
        return [tree]

    def get_cut_forest(self, epoch_fractions):
        forest = self.make_forest()
        t_max = max(getattr(tip, DATE) for tip in forest[0])
        epoch_dates = [f * t_max for f in epoch_fractions]
        insert_epoch_cuts(forest, epoch_dates, tolerance_frac=0)
        return forest, epoch_dates

    @staticmethod
    def loglikelihood(forest, model, is_marginal=True):
        for tree in forest:
            initialize_allowed_states(tree, CHARACTER, model.states)
        return sum(get_bottom_up_loglikelihood(tree=tree, character=CHARACTER, model=model,
                                               is_marginal=is_marginal, alter=True) for tree in forest)

    def check_same_likelihood(self, model_class, **kwargs):
        forest = self.make_forest()
        # the same forest stats (of the uncut forest) for both: they define the default scaling factor
        kwargs['forest_stats'] = ForestStats(forest, log=False)
        expected = [self.loglikelihood(forest, model_class(**kwargs), is_marginal) for is_marginal in (True, False)]

        cut_forest, epoch_dates = self.get_cut_forest([0.2, 0.5, 0.7])
        self.assertTrue(cut_forest[0].search_nodes(**{IS_EPOCH_CUT: True}), msg='No cut inserted')
        epoch_model = EpochModel(model_class, epoch_dates, **kwargs)
        self.assertEqual(4, epoch_model.num_epochs)
        for is_marginal, lh in zip((True, False), expected):
            self.assertAlmostEqual(lh, self.loglikelihood(cut_forest, epoch_model, is_marginal), places=8)

    def test_same_parameters_same_likelihood_F81(self):
        # identical parameters in all the epochs: the cuts must not change the likelihood
        self.check_same_likelihood(F81Model, states=HKY_STATES, sf=1.3,
                                   frequencies=np.array([0.1, 0.2, 0.3, 0.4]))

    def test_same_parameters_same_likelihood_HKY(self):
        self.check_same_likelihood(HKYModel, sf=0.8, kappa=3, frequencies=np.array([0.4, 0.1, 0.3, 0.2]))

    def test_same_parameters_same_ml_acr(self):
        # identical parameters in all the epochs: the cuts must not change the marginals,
        # the states chosen by JOINT, MAP and MPPA, or their restricted likelihoods
        kwargs = dict(states=HKY_STATES, sf=1.3, frequencies=np.array([0.1, 0.2, 0.3, 0.4]))
        forest = self.make_forest()
        kwargs['forest_stats'] = ForestStats(forest, log=False)
        cut_forest, epoch_dates = self.get_cut_forest([0.2, 0.5, 0.7])
        all_results = []
        for f, model in ((forest, F81Model(**kwargs)), (cut_forest, EpochModel(F81Model, epoch_dates, **kwargs))):
            model.freeze()
            results = ml_acr(f, CHARACTER, 'ML', model, kwargs['frequencies'], model_freeze=True)
            all_results.append({r['method']: r for r in results})
        expected, observed = all_results
        real_nodes = [n.name for n in forest[0].traverse()]
        for method in (JOINT, MAP, MPPA):
            key = RESTRICTED_LOG_LIKELIHOOD_FORMAT_STR.format(method)
            self.assertAlmostEqual(expected[method][key], observed[method][key], places=8, msg=method)
            character = get_personalized_feature_name(CHARACTER, method)
            name2states = {n.name: getattr(n, character) for n in cut_forest[0].traverse()}
            for n in forest[0].traverse():
                self.assertEqual(getattr(n, character), name2states[n.name], msg='{} {}'.format(method, n.name))
        for method in (MAP, MPPA):
            mps = observed[method][MARGINAL_PROBABILITIES]
            # no epoch cut in the marginal probabilities
            self.assertEqual(set(real_nodes), set(mps.index))
            pd.testing.assert_frame_equal(expected[method][MARGINAL_PROBABILITIES].loc[real_nodes],
                                          mps.loc[real_nodes], atol=1e-8)

    def test_marginals_are_exact(self):
        # different parameters in the epochs: compare the marginal probabilities of each node
        # with the exact ones, obtained by fixing the node in each state and summing over all the others
        forest, epoch_dates = self.get_cut_forest([0.3, 0.6])
        tree = forest[0]
        model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=ForestStats(forest, log=False))
        for k, (sf, frequencies) in enumerate(((0.5, [0.7, 0.1, 0.1, 0.1]), (3., [0.1, 0.2, 0.3, 0.4]),
                                                (1.5, [0.25, 0.05, 0.05, 0.65]))):
            model.models[k].sf *= sf
            model.models[k].frequencies = np.array(frequencies)
        initialize_allowed_states(tree, CHARACTER, model.states)
        get_bottom_up_loglikelihood(tree, CHARACTER, model, is_marginal=True, alter=False)
        calculate_top_down_likelihood(tree, CHARACTER, model)
        calculate_marginal_likelihoods(tree, CHARACTER, model)
        mps = convert_likelihoods_to_probabilities(tree, CHARACTER, model.states)

        allowed_feature = get_personalized_feature_name(CHARACTER, ALLOWED_STATES)
        for node in tree.traverse():
            if node.is_leaf() or getattr(node, IS_EPOCH_CUT, False):
                continue
            allowed = getattr(node, allowed_feature)
            exact = np.zeros(len(model.states))
            for i in range(len(model.states)):
                clamped = np.zeros(len(model.states))
                clamped[i] = 1
                node.add_feature(allowed_feature, clamped)
                exact[i] = np.exp(get_bottom_up_loglikelihood(tree, CHARACTER, model, is_marginal=True, alter=False))
            node.add_feature(allowed_feature, allowed)
            np.testing.assert_allclose(exact / exact.sum(), mps.loc[node.name].values, atol=1e-10,
                                       err_msg=node.name)

    def test_branch_and_root_use_their_epoch(self):
        forest, epoch_dates = self.get_cut_forest([0.5])
        model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=ForestStats(forest, log=False))
        model.models[0].sf, model.models[1].sf = 1., 3.
        model.models[1].frequencies = np.array([0.7, 0.1, 0.1, 0.1])
        for node in forest[0].iter_descendants():
            k = getattr(node, EPOCH)
            np.testing.assert_array_equal(model.models[k].get_Pij_t(node.dist), model.get_branch_Pij(node))
        np.testing.assert_array_equal(model.models[getattr(forest[0], EPOCH)].frequencies,
                                      model.get_root_frequencies(forest[0]))

    def test_different_parameters_change_the_likelihood(self):
        forest, epoch_dates = self.get_cut_forest([0.5])
        model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=ForestStats(forest, log=False))
        lh = self.loglikelihood(forest, model)
        model.models[1].sf = model.models[1].sf * 5
        self.assertNotAlmostEqual(lh, self.loglikelihood(forest, model), places=3)

    def test_active_epoch(self):
        forest, epoch_dates = self.get_cut_forest([0.3, 0.6])
        model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=ForestStats(forest, log=False))
        # scaling factor + 3 frequencies, for the active epoch only
        self.assertEqual(4, model.get_num_params())
        self.assertEqual(4, len(model.get_bounds()))
        before = [m.get_optimised_parameters().copy() for m in model.models]
        model.set_active_epoch(1)
        ps = before[1] * 2
        model.set_params_from_optimised(ps)
        np.testing.assert_allclose(ps, model.get_optimised_parameters())
        np.testing.assert_allclose(ps, model.models[1].get_optimised_parameters())
        for k in (0, 2):
            np.testing.assert_array_equal(before[k], model.models[k].get_optimised_parameters())
        self.assertRaises(ValueError, model.set_active_epoch, 3)
        model.freeze()
        self.assertTrue(all(0 == m.get_num_params() for m in model.models))

    def test_optimise_one_epoch(self):
        forest, epoch_dates = self.get_cut_forest([0.5])
        model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=ForestStats(forest, log=False))
        lh = self.loglikelihood(forest, model)
        epoch0 = model.models[0].get_optimised_parameters().copy()
        model.set_active_epoch(1)
        observed_frequencies = np.array([0.25, 0.25, 0.25, 0.25])
        optimised_lh = optimize_likelihood_params(forest=forest, character=CHARACTER, model=model,
                                                  observed_frequencies=observed_frequencies)
        self.assertGreaterEqual(optimised_lh, lh - 1e-6)
        self.assertAlmostEqual(optimised_lh, self.loglikelihood(forest, model), places=6)
        np.testing.assert_array_equal(epoch0, model.models[0].get_optimised_parameters())

    def test_optimise_all_epochs(self):
        # each round optimises every epoch, and the result is the likelihood of the final parameters
        forest, epoch_dates = self.get_cut_forest([0.3, 0.6])
        model = EpochModel(HKYModel, epoch_dates, forest_stats=ForestStats(forest, log=False))
        lh = self.loglikelihood(forest, model)
        model.unfix_extra_params()
        before = [m.get_optimised_parameters().copy() for m in model.models]
        optimised_lh = optimise_likelihood(forest=forest, character=CHARACTER, model=model,
                                           observed_frequencies=np.array([0.25, 0.25, 0.25, 0.25]))
        self.assertGreater(optimised_lh, lh)
        self.assertAlmostEqual(optimised_lh, self.loglikelihood(forest, model), places=6)
        for k, m in enumerate(model.models):
            self.assertFalse(np.allclose(before[k], m.get_optimised_parameters()),
                             msg='Epoch {} was not optimised'.format(k))
        self.assertEqual(0, model.active_epoch)

    def test_epochs_at_least_as_good_as_one_model(self):
        # starting from the optimum without epochs, the epochs can only improve the likelihood
        observed_frequencies = np.array([0.25, 0.25, 0.25, 0.25])
        forest = self.make_forest()
        forest_stats = ForestStats(forest, log=False)
        model = F81Model(states=HKY_STATES, forest_stats=forest_stats)
        lh = optimise_likelihood(forest=forest, character=CHARACTER, model=model,
                                 observed_frequencies=observed_frequencies)
        cut_forest, epoch_dates = self.get_cut_forest([0.5])
        epoch_model = EpochModel(F81Model, epoch_dates, states=HKY_STATES, forest_stats=forest_stats)
        for m in epoch_model.models:
            m.sf, m.frequencies = model.sf, model.frequencies.copy()
        epoch_lh = optimise_likelihood(forest=cut_forest, character=CHARACTER, model=epoch_model,
                                       observed_frequencies=observed_frequencies)
        self.assertGreaterEqual(epoch_lh, lh - 1e-6)

    def test_fix_extra_params_in_all_epochs(self):
        forest, epoch_dates = self.get_cut_forest([0.5])
        model = EpochModel(HKYModel, epoch_dates, forest_stats=ForestStats(forest, log=False))
        model.fix_extra_params()
        self.assertTrue(model.extra_params_fixed())
        self.assertTrue(all(m.extra_params_fixed() for m in model.models))
        model.unfix_extra_params()
        self.assertFalse(any(m.extra_params_fixed() for m in model.models))

    def test_epoch_observed_frequencies(self):
        # epoch 0 (before 2): 12 annotated tips (8 A, 4 C); epoch 1: 3 tips, too few for frequencies of their own
        tree = make_tree('({},(c1:1,c2:1,t1:1)n:2)r;'.format(','.join('a{}:1'.format(i) for i in range(12))))
        for tip in tree:
            tip.add_feature(CHARACTER, {'A'} if tip.name.startswith('a') and int(tip.name[1:]) < 8 else {'C'})
        insert_epoch_cuts([tree], [2])
        frequencies = calculate_epoch_observed_freqs(CHARACTER, [tree], HKY_STATES, 2)
        # (the absent states get the minimal frequency, not 0)
        np.testing.assert_allclose([2 / 3, 1 / 3, 0, 0], frequencies[0], atol=1e-5)
        self.assertTrue(np.all(frequencies[0] >= MIN_EPOCH_FREQUENCY / 2))
        self.assertAlmostEqual(1, frequencies[0].sum())
        self.assertIsNone(frequencies[1])
        self.assertIsNotNone(calculate_epoch_observed_freqs(CHARACTER, [tree], HKY_STATES, 2, min_tips=3)[1])

        # EFT uses the frequencies of the epoch, or those of the whole forest if the epoch has none
        forest_frequencies = np.array([0.4, 0.3, 0.2, 0.1])
        model = EpochModel(EFTModel, [2], epoch_observed_frequencies=frequencies, states=HKY_STATES,
                           forest_stats=ForestStats([tree], log=False), observed_frequencies=forest_frequencies)
        np.testing.assert_allclose(frequencies[0], model.models[0].frequencies)
        np.testing.assert_allclose(forest_frequencies, model.models[1].frequencies)

    def test_eft_with_states_absent_from_an_epoch(self):
        # epoch 0 (dates < 2.5): tips in A and B; epoch 1: all the tips in A (B absent, i.e. a zero observed
        # frequency), which used to crash EFT (division by 0 in the top-down ratio of the epoch frequencies)
        for early, late in (('B', 'A'), ('A', 'B')):
            tree = make_tree('(({e},{l})x:1,({l2})y:1)r;'.format(
                e=','.join('e{}:1'.format(i) for i in range(4)), l=','.join('l{}:2.5'.format(i) for i in range(4)),
                l2=','.join('m{}:2'.format(i) for i in range(4))))
            for tip in tree:
                tip.add_feature(CHARACTER, {early} if tip.name.startswith('e') and int(tip.name[1:]) < 2 else {late})
            stats = ForestStats([tree], log=False)
            insert_epoch_cuts([tree], [2.5], tolerance_frac=0)
            states = np.array(['A', 'B'])
            frequencies = calculate_epoch_observed_freqs(CHARACTER, [tree], states, 2, min_tips=3)
            for f in frequencies:
                self.assertTrue(np.all(f >= MIN_EPOCH_FREQUENCY / 2))
                self.assertAlmostEqual(1, f.sum())
            model = EpochModel(EFTModel, [2.5], epoch_observed_frequencies=frequencies, states=states,
                               forest_stats=stats, observed_frequencies=np.array([0.5, 0.5]))
            results = ml_acr([tree], CHARACTER, 'MPPA', model, np.array([0.5, 0.5]))
            self.assertTrue(np.isfinite(results[0]['log_likelihood']))
            self.assertFalse(results[0][MARGINAL_PROBABILITIES].isnull().any().any())

    def test_save_parameters(self):
        forest, epoch_dates = self.get_cut_forest([0.5])
        model = EpochModel(HKYModel, epoch_dates, forest_stats=ForestStats(forest, log=False))
        buffer = io.StringIO()
        model.save_parameters(buffer)
        keys = [line.split('\t')[0] for line in buffer.getvalue().splitlines()]
        self.assertEqual(['model', 'num_nodes', 'num_tips', 'epoch_boundary_0'], keys[:4])
        for k in (0, 1):
            for key in ('scaling_factor', 'smoothing_factor', 'kappa', 'A', 'T'):
                self.assertIn('{}.epoch_{}'.format(key, k), keys)
        self.assertEqual(len(keys), len(set(keys)))


class EpochPipelineTest(unittest.TestCase):
    """Epoch-based inference through pastml_pipeline (--epochs) and acr (epoch_dates)."""

    def setUp(self):
        random.seed(11)
        np.random.seed(11)
        tree = Tree()
        tree.populate(30, random_branches=True)
        for i, node in enumerate(tree.traverse('preorder')):
            node.name = 'n{}'.format(i)
            node.dist = max(node.dist, 0.01)
        self.tree = tree
        self.work_dir = tempfile.TemporaryDirectory()
        self.tree_file = os.path.join(self.work_dir.name, 'tree.nwk')
        tree.write(outfile=self.tree_file, format=1, format_root_node=True)
        self.data_file = os.path.join(self.work_dir.name, 'data.tab')
        self.df = pd.DataFrame({CHARACTER: [random.choice('ABC') for _ in tree]},
                               index=pd.Index([tip.name for tip in tree], name='id'))
        self.df.to_csv(self.data_file, sep='\t')

    def tearDown(self):
        self.work_dir.cleanup()

    def run_pipeline(self, out='out', **kwargs):
        pastml_pipeline(tree=self.tree_file, data=self.data_file, columns=[CHARACTER],
                        epochs=[0.5], epoch_type='relative',
                        work_dir=os.path.join(self.work_dir.name, out), **kwargs)

    def test_unsupported_options(self):
        message = 'Epoch-based inference'
        self.assertRaisesRegex(NotImplementedError, message, self.run_pipeline, prediction_method='ALL')
        for method in ('DOWNPASS', 'COPY'):
            self.assertRaisesRegex(ValueError, message, self.run_pipeline, prediction_method=method)
        for option in ('smoothing', 'frequency_smoothing', 'resolve_polytomies'):
            self.assertRaisesRegex(NotImplementedError, message, self.run_pipeline,
                                   prediction_method='JOINT', **{option: True})
        self.assertRaisesRegex(NotImplementedError, message, self.run_pipeline, prediction_method='JOINT',
                               parameters=self.data_file)
        # the same checks when acr is called directly
        self.assertRaisesRegex(NotImplementedError, message, acr, [self.tree.copy()], df=self.df,
                               prediction_method='ALL', epoch_dates=[0.5])

    def test_pipeline(self):
        for method in ('JOINT', 'MAP', 'MPPA', 'ML'):
            with self.subTest(method=method):
                self.check_pipeline(method)

    def check_pipeline(self, method):
        self.run_pipeline(out=method, prediction_method=method, model='F81')
        out_dir = os.path.join(self.work_dir.name, method)
        # the parameters of each epoch
        param_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.startswith('params.'))
        params = pd.read_csv(param_file, sep='\t', index_col=0)['value']
        self.assertIn('epoch_boundary_0', params.index)
        for k in (0, 1):
            self.assertIn('scaling_factor.epoch_{}'.format(k), params.index)
        # the forest stats are those of the uncut tree
        self.assertEqual(len(list(self.tree.traverse())), int(params['num_nodes']))
        # a state for each node of the input tree, and no epoch cut in the outputs
        node_names = {n.name for n in self.tree.traverse()}
        states = pd.read_csv(os.path.join(out_dir, 'combined_ancestral_states.tab'), sep='\t', index_col=0)
        self.assertEqual(node_names, set(states.index))
        # (a node with several MPPA states has one row per state, with the other methods' states only in one)
        self.assertTrue((states.groupby(level=0).count() > 0).all().all())
        if method != 'JOINT':
            mp_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                           if f.startswith('marginal_probabilities'))
            mps = pd.read_csv(mp_file, sep='\t', index_col=0)
            self.assertEqual(node_names, set(mps.index))
            np.testing.assert_allclose(1, mps.sum(axis=1))
        out_tree_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith('.nwk'))
        out_tree = Tree(out_tree_file, format=3)
        self.assertEqual(len(list(self.tree.traverse())), len(list(out_tree.traverse())))
        self.assertEqual(0, self.tree.robinson_foulds(out_tree, unrooted_trees=False)[0])

    def test_acr(self):
        forest = [self.tree.copy()]
        nwk = forest[0].write(format=1, format_root_node=True)
        t_max = max(tip.get_distance(forest[0]) for tip in forest[0])
        results = acr(forest, df=self.df, prediction_method='JOINT', epoch_dates=[t_max / 3, 2 * t_max / 3])
        model = results[0]['model']
        self.assertIsInstance(model, EpochModel)
        self.assertEqual(3, model.num_epochs)
        self.assertEqual(len(list(self.tree.traverse())), model.forest_stats.num_nodes)
        # the cuts are removed: the same tree, with a state on each node
        self.assertEqual(nwk, forest[0].write(format=1, format_root_node=True))
        for n in forest[0].traverse():
            self.assertTrue(getattr(n, CHARACTER, None), msg='No state for {}'.format(n.name))
            self.assertFalse(hasattr(n, EPOCH) or hasattr(n, IS_EPOCH_CUT))




def make_dated_forest(seed, root_dates=(2000., 2003., 2008.), n_tips=15, scale=3):
    """
    A forest of random trees with uniquely named nodes, whose roots have the given dates
    (by default the last tree starts after 2005, the boundary used in the tests).
    """
    random.seed(seed)
    np.random.seed(seed)
    forest = []
    for t, root_date in enumerate(root_dates):
        tree = Tree()
        tree.populate(n_tips, random_branches=True)
        for i, node in enumerate(tree.traverse('preorder')):
            node.name = 't{}_n{}'.format(t, i)
            node.dist = max(node.dist, 0.01) * scale
        annotate_dates([tree], [root_date])
        forest.append(tree)
    return forest


class EpochForestTest(unittest.TestCase):
    """Epoch-based inference on a forest whose trees start at different dates."""

    EPOCH_DATES = [2005.]

    def setUp(self):
        self.forest = make_dated_forest(5)
        self.tip2state = {tip.name: random.choice(HKY_STATES) for tree in self.forest for tip in tree}
        for tree in self.forest:
            for tip in tree:
                tip.add_feature(CHARACTER, {self.tip2state[tip.name]})

    def test_cuts_in_a_forest(self):
        forest = [tree.copy() for tree in self.forest]
        nwks = [tree.write(format=1, format_root_node=True) for tree in forest]
        insert_epoch_cuts(forest, self.EPOCH_DATES, tolerance_frac=0)
        # the first tree crosses the boundary, the last one starts after it (all its branches in epoch 1)
        self.assertTrue(forest[0].search_nodes(**{IS_EPOCH_CUT: True}))
        self.assertFalse(forest[2].search_nodes(**{IS_EPOCH_CUT: True}))
        self.assertTrue(all(1 == getattr(n, EPOCH) for n in forest[2].traverse()))
        self.assertEqual(0, getattr(forest[0], EPOCH))
        remove_epoch_cuts(forest)
        self.assertEqual(nwks, [tree.write(format=1, format_root_node=True) for tree in forest])

    def test_same_parameters_same_ml_acr(self):
        # identical parameters in both epochs: the same results as without epochs, on each tree of the forest
        kwargs = dict(states=HKY_STATES, sf=1.3, frequencies=np.array([0.1, 0.2, 0.3, 0.4]),
                      forest_stats=ForestStats(self.forest, log=False))
        forest = [tree.copy() for tree in self.forest]
        cut_forest = [tree.copy() for tree in self.forest]
        insert_epoch_cuts(cut_forest, self.EPOCH_DATES, tolerance_frac=0)
        all_results = []
        for f, model in ((forest, F81Model(**kwargs)),
                         (cut_forest, EpochModel(F81Model, self.EPOCH_DATES, **kwargs))):
            model.freeze()
            results = ml_acr(f, CHARACTER, 'ML', model, kwargs['frequencies'], model_freeze=True)
            all_results.append({r['method']: r for r in results})
        expected, observed = all_results
        real_nodes = [n.name for tree in forest for n in tree.traverse()]
        for method in (JOINT, MAP, MPPA):
            key = RESTRICTED_LOG_LIKELIHOOD_FORMAT_STR.format(method)
            self.assertAlmostEqual(expected[method][key], observed[method][key], places=8, msg=method)
            character = get_personalized_feature_name(CHARACTER, method)
            name2states = {n.name: getattr(n, character) for tree in cut_forest for n in tree.traverse()}
            for n in (n for tree in forest for n in tree.traverse()):
                self.assertEqual(getattr(n, character), name2states[n.name], msg='{} {}'.format(method, n.name))
        for method in (MAP, MPPA):
            mps = observed[method][MARGINAL_PROBABILITIES]
            self.assertEqual(set(real_nodes), set(mps.index))
            pd.testing.assert_frame_equal(expected[method][MARGINAL_PROBABILITIES].loc[real_nodes],
                                          mps.loc[real_nodes], atol=1e-8)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as work_dir:
            tree_file = os.path.join(work_dir, 'forest.nwk')
            with open(tree_file, 'w') as f:
                f.write('\n'.join(tree.write(format=1, format_root_node=True) for tree in self.forest) + '\n')
            data_file = os.path.join(work_dir, 'data.tab')
            pd.DataFrame({CHARACTER: [self.tip2state[tip.name] for tree in self.forest for tip in tree]},
                         index=pd.Index([tip.name for tree in self.forest for tip in tree], name='id')) \
                .to_csv(data_file, sep='\t')
            node_names = {n.name for tree in self.forest for n in tree.traverse()}
            for method in ('JOINT', 'MAP', 'MPPA'):
                with self.subTest(method=method):
                    out_dir = os.path.join(work_dir, method)
                    pastml_pipeline(tree=tree_file, data=data_file, columns=[CHARACTER], prediction_method=method,
                                    root_date=['2000', '2003', '2008'], epochs=self.EPOCH_DATES,
                                    epoch_type='date', work_dir=out_dir)
                    param_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                                      if f.startswith('params.'))
                    params = pd.read_csv(param_file, sep='\t', index_col=0)['value']
                    self.assertAlmostEqual(2005, float(params['epoch_boundary_0']))
                    self.assertEqual(len(node_names), int(params['num_nodes']))
                    states = pd.read_csv(os.path.join(out_dir, 'combined_ancestral_states.tab'), sep='\t',
                                         index_col=0)
                    self.assertEqual(node_names, set(states.index))
                    self.assertFalse(states.isnull().any().any())
                    if method != 'JOINT':
                        mp_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                                       if f.startswith('marginal_probabilities'))
                        self.assertEqual(node_names, set(pd.read_csv(mp_file, sep='\t', index_col=0).index))
                    # the same trees in the output, without the epoch cuts
                    out_tree_file = next(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith('.nwk'))
                    out_forest = read_forest(out_tree_file)
                    self.assertEqual(len(self.forest), len(out_forest))
                    for tree, out_tree in zip(self.forest, out_forest):
                        self.assertEqual({n.name for n in tree.traverse()}, {n.name for n in out_tree.traverse()})
                        self.assertEqual(0, tree.robinson_foulds(out_tree, unrooted_trees=False)[0])


if __name__ == '__main__':
    unittest.main()
