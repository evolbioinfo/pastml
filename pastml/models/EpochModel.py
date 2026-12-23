import io

from pastml import NUM_NODES, NUM_TIPS
from pastml.models import MODEL
from pastml.tree import EPOCH

EPOCH_BOUNDARY = 'epoch_boundary'
EPOCH_SUFFIX = '.epoch_{}'


class EpochModel(object):
    """
    A model with its own parameters in each epoch: it holds one model of the same class per epoch.

    The tree(s) must have been cut at the epoch boundaries (see pastml.epochs.insert_epoch_cuts),
    so that each branch belongs to one epoch, given by the EPOCH feature of the node below it.
    The likelihood code calls get_branch_Pij and get_root_frequencies,
    which use the model of the branch's (or the root's) epoch.

    The parameter optimisation is done one epoch at a time (see set_active_epoch):
    the optimiser methods (get_num_params, get_bounds, get_optimised_parameters, set_params_from_optimised, ...)
    only concern the parameters of the active epoch, the other epochs are kept as they are.
    """

    def __init__(self, model_class, epoch_dates, **kwargs):
        """
        :param model_class: the model class to be used in each epoch, e.g. pastml.models.F81Model.F81Model
        :param epoch_dates: the epoch boundaries (as dates), in increasing order (see pastml.epochs.get_epoch_dates):
            n boundaries define n + 1 epochs
        :type epoch_dates: list(float)
        :param kwargs: the arguments for the model of each epoch (the same for all the epochs)
        """
        self._epoch_dates = list(epoch_dates)
        self._models = [model_class(**kwargs) for _ in range(len(self._epoch_dates) + 1)]
        self._active_epoch = 0
        self._is_stationary = False

    def __str__(self):
        return 'Model {} for character {} with parameter values:\n{}'\
            .format(self.name, self._models[0]._character, self._print_parameters())

    # Epochs

    @property
    def models(self):
        return self._models

    @property
    def epoch_dates(self):
        return self._epoch_dates

    @property
    def num_epochs(self):
        return len(self._models)

    @property
    def active_epoch(self):
        return self._active_epoch

    def set_active_epoch(self, epoch):
        """
        Sets the epoch whose parameters are seen (and changed) by the optimiser methods.

        :param epoch: epoch index, from 0 to num_epochs - 1
        :type epoch: int
        """
        if not 0 <= epoch < self.num_epochs:
            raise ValueError('The epoch index must be between 0 and {}, got {}.'.format(self.num_epochs - 1, epoch))
        self._active_epoch = epoch

    @property
    def _active_model(self):
        return self._models[self._active_epoch]

    @property
    def is_stationary(self):
        return self._is_stationary

    # Likelihood calculation

    def get_branch_Pij(self, node):
        """
        Returns the probability matrix for the branch above the given node, using the model of its epoch.
        """
        return self._models[getattr(node, EPOCH)].get_Pij_t(node.dist)

    def get_root_frequencies(self, root):
        """
        Returns the state frequencies of the root's epoch (root prior).
        """
        return self._models[getattr(root, EPOCH)].frequencies

    # Attributes common to all the epochs

    @property
    def name(self):
        return self._models[0].name

    @property
    def states(self):
        return self._models[0].states

    @property
    def tau(self):
        return self._models[0].tau

    @property
    def forest_stats(self):
        return self._models[0].forest_stats

    @forest_stats.setter
    def forest_stats(self, forest_stats):
        for model in self._models:
            model.forest_stats = forest_stats

    def freeze(self):
        for model in self._models:
            model.freeze()

    # Optimiser methods: they concern the active epoch only

    @property
    def frequencies(self):
        return self._active_model.frequencies

    @frequencies.setter
    def frequencies(self, frequencies):
        self._active_model.frequencies = frequencies

    @property
    def _optimise_frequencies(self):
        return getattr(self._active_model, '_optimise_frequencies', False)

    def get_num_params(self):
        return self._active_model.get_num_params()

    def get_bounds(self):
        return self._active_model.get_bounds()

    def get_optimised_parameters(self):
        return self._active_model.get_optimised_parameters()

    def set_params_from_optimised(self, ps, **kwargs):
        self._active_model.set_params_from_optimised(ps, **kwargs)

    def extra_params_fixed(self):
        return self._active_model.extra_params_fixed()

    def fix_extra_params(self):
        self._active_model.fix_extra_params()

    def unfix_extra_params(self):
        self._active_model.unfix_extra_params()

    def basic_params_fixed(self):
        return self._active_model.basic_params_fixed()

    # Output

    def _print_basic_parameters(self):
        return self._print_epochs(lambda model: model._print_basic_parameters())

    def _print_parameters(self):
        return self._print_epochs(lambda model: model._print_parameters())

    def _print_epochs(self, print_model):
        bounds = [None] + self._epoch_dates + [None]
        return ''.join('\tepoch {} ({} - {}){}:\n{}'
                       .format(k, '{:g}'.format(bounds[k]) if bounds[k] is not None else 'oldest root',
                               '{:g}'.format(bounds[k + 1]) if bounds[k + 1] is not None else 'latest tip',
                               ' (active)' if k == self._active_epoch and self.num_epochs > 1 else '',
                               print_model(model))
                       for (k, model) in enumerate(self._models))

    def save_parameters(self, filehandle):
        """
        Writes the parameter values to the parameter file: the model, the numbers of nodes and tips,
        the epoch boundaries (epoch_boundary_<k>), then the parameters of each epoch k,
        with the suffix .epoch_<k> added to their names (e.g. scaling_factor.epoch_0).

        :param filehandle: filehandle for the file where the parameter values should be written.
        :return: void
        """
        filehandle.write('{}\t{}\n'.format(MODEL, self.name))
        filehandle.write('{}\t{}\n'.format(NUM_NODES, self.forest_stats.num_nodes))
        filehandle.write('{}\t{}\n'.format(NUM_TIPS, self.forest_stats.num_tips))
        for k, epoch_date in enumerate(self._epoch_dates):
            filehandle.write('{}_{}\t{}\n'.format(EPOCH_BOUNDARY, k, epoch_date))
        common_keys = {MODEL, NUM_NODES, NUM_TIPS}
        for k, model in enumerate(self._models):
            buffer = io.StringIO()
            model.save_parameters(buffer)
            for line in buffer.getvalue().splitlines():
                key, value = line.split('\t', 1)
                if key not in common_keys:
                    filehandle.write('{}{}\t{}\n'.format(key, EPOCH_SUFFIX.format(k), value))
