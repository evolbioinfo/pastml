from ete3 import Tree
import logging
from enum import Enum

from pastml.tree import DATE

# Maximal mismatch between a node date and its parent date + branch length,
# as a fraction of the time span of the tree(s)
DATE_TOLERANCE = 0.01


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
