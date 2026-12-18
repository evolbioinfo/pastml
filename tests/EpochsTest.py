# Execute from the project root:
# $ python -m unittest tests.EpochsTest -v

import random
import unittest

from ete3 import Tree

from pastml.epochs import get_epoch_dates, check_dates, insert_epoch_cuts, remove_epoch_cuts, EpochsType
from pastml.tree import annotate_dates, DATE, EPOCH, EPOCH_DATE, IS_EPOCH_CUT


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


if __name__ == '__main__':
    unittest.main()
