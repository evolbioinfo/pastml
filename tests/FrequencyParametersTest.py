import types
import unittest

import numpy as np

from pastml.models.F81Model import F81Model

STATES = np.array(['A', 'B', 'C'])
FOREST_STATS = types.SimpleNamespace(avg_nonzero_brlen=1., num_nodes=19, num_tips=10, forest_length=18.)


class FrequencyParametersTest(unittest.TestCase):

    def test_missing_state_gets_min_frequency(self):
        model = F81Model(states=STATES, forest_stats=FOREST_STATS,
                         parameter_file={'A': 0.6, 'B': 0.4}, reoptimise=True)
        # min(1 / num_tips, smallest given frequency) / 2 = 0.05, then normalised
        np.testing.assert_allclose(model.frequencies, np.array([0.6, 0.4, 0.05]) / 1.05)
        self.assertTrue(np.all(np.isfinite(model.get_optimised_parameters())))

    def test_starting_frequencies_are_normalised(self):
        model = F81Model(states=STATES, forest_stats=FOREST_STATS,
                         parameter_file={'A': 3, 'B': 1, 'C': 1}, reoptimise=True)
        np.testing.assert_allclose(model.frequencies, [0.6, 0.2, 0.2])

    def test_fixed_frequencies_are_kept(self):
        model = F81Model(states=STATES, forest_stats=FOREST_STATS,
                         parameter_file={'A': 0.5, 'B': 0.3, 'C': 0.2}, reoptimise=False)
        np.testing.assert_allclose(model.frequencies, [0.5, 0.3, 0.2])
