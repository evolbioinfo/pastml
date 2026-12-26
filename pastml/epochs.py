from ete3 import Tree
import logging
from enum import Enum
from bisect import bisect_left, bisect_right

from pastml.tree import DATE, IS_EPOCH_CUT, EPOCH_DATE, EPOCH

# Maximal mismatch between a node date and its parent date + branch length,
# as a fraction of the time span of the tree(s)
DATE_TOLERANCE = 0.01

# max optimization iterations
OPT_EPOCHS_MAX_ITER = 32

# log-likelihood convergence threshold
OPT_EPOCHS_LH_EPSILON = 1e-1

# min number of annotated tips in an epoch to start its optimisation from its own observed frequencies
# (otherwise the observed frequencies of the whole forest are used)
OPT_EPOCHS_MIN_TIPS = 10

# minimal state frequency in an epoch's observed frequencies (a zero would break the likelihood,
# e.g. with EFT, whose frequencies are fixed to the observed ones)
MIN_EPOCH_FREQUENCY = 1e-6

class EpochsType(str, Enum):
    EPOCHS_DATE = 'date'
    EPOCHS_SINCE_ROOT = 'since_root'
    EPOCHS_RELATIVE = 'relative'


def get_epoch_dates(forest, epochs, epoch_type=EpochsType.EPOCHS_DATE):
    """
    Converts the epoch boundaries (as given with --epochs) into dates on the tree(s).
    The time is common to all the trees of a forest: 0 (for since_root and relative)
    is the date of the oldest root, and 1 (for relative) the date of the latest tip.

    :param forest: the tree(s), with all the nodes annotated with dates (see pastml.tree.annotate_dates)
    :type forest: list(ete3.Tree)
    :param epochs: the boundaries between consecutive epochs, in increasing order
    :type epochs: list(float)
    :param epoch_type: how the boundaries are given (see pastml.epochs.EpochsType)
    :type epoch_type: str or pastml.epochs.EpochsType
    :return: the boundaries as dates, in increasing order
    :rtype: list(float)
    """
    t_min = min(getattr(root, DATE) for root in forest)
    t_max = max(getattr(tip, DATE) for root in forest for tip in root)

    check_dates(forest, tolerance=DATE_TOLERANCE * (t_max - t_min))

    if EpochsType.EPOCHS_DATE == epoch_type:
        epoch_dates = list(epochs)
    elif EpochsType.EPOCHS_SINCE_ROOT == epoch_type:
        epoch_dates = [t_min + e for e in epochs]
    else:
        epoch_dates = [t_min + e * (t_max - t_min) for e in epochs]

    # A boundary outside the tree(s) time span would leave an epoch with no branches
    for e, d in zip(epochs, epoch_dates):
        if d <= t_min or d >= t_max:
            raise ValueError('The epoch boundary {:g} ({}) corresponds to the date {:g}, '
                             'which is outside the time span of the tree(s), from {:g} (oldest root) '
                             'to {:g} (latest tip).'
                             .format(e, EpochsType(epoch_type).value, d, t_min, t_max))

    # Check that the epochs are not too short: the boundaries must be at least
    # DATE_TOLERANCE * (t_max - t_min) apart from each other, from the oldest root and from the latest tip
    min_gap = DATE_TOLERANCE * (t_max - t_min)
    if epoch_dates[0] - t_min < min_gap:
        raise ValueError('The first epoch boundary {:g} is less than {:g}% of the time span apart '
                         'from the oldest root date {:g}.'
                         .format(epoch_dates[0], 100 * DATE_TOLERANCE, t_min))
    for i in range(len(epoch_dates) - 1):
        if epoch_dates[i + 1] - epoch_dates[i] < min_gap:
            raise ValueError('The epoch boundaries {:g} (index {}) and {:g} (index {}) '
                             'are less than {:g}% of the time span apart.'
                             .format(epoch_dates[i], i, epoch_dates[i + 1], i + 1, 100 * DATE_TOLERANCE))
    if t_max - epoch_dates[-1] < min_gap:
        raise ValueError('The last epoch boundary {:g} is less than {:g}% of the time span apart '
                         'from the latest tip date {:g}.'
                         .format(epoch_dates[-1], 100 * DATE_TOLERANCE, t_max))

    logging.getLogger('pastml').debug('Epoch boundaries (as dates): {}.'
                                      .format(', '.join('{:g}'.format(d) for d in epoch_dates)))
    return epoch_dates


def check_dates(forest, tolerance):
    """
    Checks that the dates are consistent with the branch lengths: date(node) = date(parent) + node.dist.
    This is the case for trees dated with a dating method (e.g. LSD2), or with a root date and
    branch lengths in time units, but not for trees where only (some of) the tips are dated.

    :param forest: the tree(s), with all the nodes annotated with dates (see pastml.tree.annotate_dates)
    :type forest: list(ete3.Tree)
    :param tolerance: maximal allowed mismatch, in time units
    :type tolerance: float
    :raises ValueError: if some nodes are inconsistent
    """
    inconsistent = [(n, getattr(n, DATE) - getattr(n.up, DATE) - n.dist)
                    for root in forest for n in root.iter_descendants()
                    if abs(getattr(n, DATE) - getattr(n.up, DATE) - n.dist) > tolerance]
    if inconsistent:
        node, mismatch = max(inconsistent, key=lambda _: abs(_[1]))
        raise ValueError('Epoch-based inference needs dates consistent with the branch lengths '
                         '(date of a node = date of its parent + branch length), '
                         'but {} node(s) out of {} are not (tolerance {:g}): '
                         'e.g. {} is dated {:g}, its parent {:g}, and its branch length is {:g}. '
                         'Please date your tree(s), e.g. with LSD2, or provide a root date (--root_date) '
                         'with branch lengths in time units.'
                         .format(len(inconsistent), sum(len(list(root.iter_descendants())) for root in forest),
                                 tolerance, node.name, getattr(node, DATE), getattr(node.up, DATE), node.dist))


def is_supressible(node):
    """
    Checks if the node is an epoch cut (see insert_epoch_cuts),
    i.e. a node with one child that was inserted on a branch, and can be removed.

    :param node: the node to check
    :type node: ete3.TreeNode
    :rtype: bool
    """
    return getattr(node, IS_EPOCH_CUT, False) and len(node.children) == 1


def insert_epoch_cuts(forest, epoch_dates, tolerance_frac=DATE_TOLERANCE):
    """
    Inserts a node with one child (an epoch cut) on every branch that crosses an epoch boundary,
    so that every branch belongs to one epoch. A branch crossing several boundaries gets several cuts.
    Nodes dated within the tolerance from a boundary are considered to lie on the closest one
    (no cut is then needed next to them, which avoids very short branches).

    Every node gets the feature EPOCH: the index of the epoch of the branch above it
    (0 = before the first boundary, len(epoch_dates) = after the last one).
    For a root, it is the epoch of the branches below it (a root lying on the boundary k gets EPOCH = k + 1).
    A node lying on the boundary k (a cut, or an existing node within the tolerance) gets EPOCH = k
    (the branch above it ends at the boundary).

    The cuts get the features IS_EPOCH_CUT = True, EPOCH_DATE and DATE = the boundary date,
    and a unique name. Existing nodes within the tolerance from a boundary get the feature EPOCH_DATE.

    :param forest: the tree(s), with all the nodes annotated with dates (see pastml.tree.annotate_dates)
    :type forest: list(ete3.Tree)
    :param epoch_dates: the epoch boundaries as dates, in increasing order (see get_epoch_dates)
    :type epoch_dates: list(float)
    :param tolerance_frac: the tolerance as a fraction of the time span of the forest (0 for no tolerance)
    :type tolerance_frac: float
    """
    t_min = min(getattr(root, DATE) for root in forest)
    t_max = max(getattr(tip, DATE) for root in forest for tip in root)
    tolerance = tolerance_frac * (t_max - t_min)

    # First, move the existing nodes (including the roots) that are close to a boundary onto the closest one.
    # This keeps the order of the dates (a node is never moved before its parent's boundary),
    # so the epochs never decrease from the root to the tips.
    def effective_date(n):
        return getattr(n, EPOCH_DATE, getattr(n, DATE))

    for root in forest:
        for node in root.traverse('preorder'):
            node_date = getattr(node, DATE)
            k = min(range(len(epoch_dates)), key=lambda i: abs(node_date - epoch_dates[i]))
            if abs(node_date - epoch_dates[k]) < tolerance:
                node.add_feature(EPOCH_DATE, epoch_dates[k])
            # bisect_left: a node lying exactly on the boundary k is in the epoch k (i.e., the epoch before the boundary),
            # except for a root (no branch above it), which is in the epoch of its branches, i.e. k + 1 (bisect_right)
            bisect = bisect_right if node.is_root() else bisect_left
            epoch = bisect(epoch_dates, effective_date(node))
            # A node never gets an earlier epoch than its parent: this happens only to a branch lying
            # on the boundary of a root (both moved onto it), which is then in the root's epoch
            if not node.is_root():
                epoch = max(epoch, getattr(node.up, EPOCH))
            node.add_feature(EPOCH, epoch)

    # Then insert the cuts on the branches that cross a boundary
    counter = 0
    for root in forest:
        # the list is needed as we modify the tree while iterating
        for node in list(root.iter_descendants('preorder')):
            parent = node.up
            parent_date, node_date = getattr(parent, DATE), getattr(node, DATE)
            cut_indices = [k for (k, epoch_date) in enumerate(epoch_dates)
                           if effective_date(parent) < epoch_date < effective_date(node)]
            if not cut_indices:
                continue

            # The cuts are placed in proportion to the branch length,
            # which might slightly differ from the date difference (see check_dates)
            dist = node.dist
            position = 0
            # keep the position of the node among its siblings
            i = parent.children.index(node)
            parent.remove_child(node)
            for k in cut_indices:
                cut_position = (epoch_dates[k] - parent_date) / (node_date - parent_date) * dist
                cut = parent.__class__(name='{}.epoch_cut_{}'.format(node.name, counter), dist=cut_position - position)
                cut.add_feature(IS_EPOCH_CUT, True)
                cut.add_feature(EPOCH_DATE, epoch_dates[k])
                cut.add_feature(DATE, epoch_dates[k])
                cut.add_feature(EPOCH, k)
                parent.children.insert(i, cut)
                cut.up = parent
                parent, i, position = cut, 0, cut_position
                counter += 1
            parent.add_child(node, dist=dist - position)

    logging.getLogger('pastml').debug('Inserted {} epoch cut(s).'.format(counter))


def remove_epoch_cuts(forest):
    """
    Removes the epoch cuts (see insert_epoch_cuts): the branches above and below each cut are merged.
    Also removes the epoch features (IS_EPOCH_CUT, EPOCH_DATE, EPOCH) from the remaining nodes.

    :param forest: the tree(s) with epoch cuts
    :type forest: list(ete3.Tree)
    """
    for root in forest:
        # the list is needed as we modify the tree while iterating
        for node in list(root.traverse('postorder')):
            if is_supressible(node):
                child, parent = node.children[0], node.up
                child.dist += node.dist
                # keep the position of the child among its siblings
                i = parent.children.index(node)
                node.remove_child(child)
                parent.children[i] = child
                child.up = parent
                node.up = None
        for node in root.traverse():
            for feature in (IS_EPOCH_CUT, EPOCH_DATE, EPOCH):
                if hasattr(node, feature):
                    node.del_feature(feature)

    return