import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import BotNeuralNet
from NNAgent import NNAgent


class GammaExperimentTests(unittest.TestCase):
    def test_gamma_runs_share_starting_weights_but_resume_separately(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = BotNeuralNet()
            source = root / "training/qlearning-nn-bipolarsigmoid" / config.pretrain_path
            pretrained = NNAgent(hiddenNodes=config.layers, seed=9, learningRate=.02)
            pretrained.episodes = 55
            pretrained.saveWeights(source)
            original = source.read_bytes()
            destinations = []
            for gamma in (0.0, .5):
                config.g = gamma
                destination = config.prepare_online(root)
                destinations.append(destination)
                agent = NNAgent(hiddenNodes=config.layers)
                agent.loadWeights(destination)
                self.assertEqual(agent.gamma, gamma)
                self.assertEqual(agent.network.learningRate, config.n)
                self.assertEqual(agent.episodes, 0)
                self.assertEqual(agent.epsilon, .25)
                for actual, expected in zip(agent.network.weights, pretrained.network.weights):
                    np.testing.assert_array_equal(actual, expected)
                agent.episodes = 400
                agent.decay_epsilon()
                agent.network.weights[0][0, 0] += .1
                agent.saveWeights(destination)
                saved = destination.read_bytes()
                config.prepare_online(root)
                self.assertEqual(destination.read_bytes(), saved)
                config.training = False
                config.prepare_online(root)
                self.assertEqual(destination.read_bytes(), saved)
                config.training = True
            self.assertNotEqual(*destinations)
            self.assertEqual(source.read_bytes(), original)

    def test_evaluation_does_not_initialize_new_experiment(self):
        config = BotNeuralNet()
        config.training = False
        config.g = .5
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                config.prepare_online(directory)

    def test_gamma_095_keeps_existing_results_path(self):
        config = BotNeuralNet()
        config.g = .95
        self.assertTrue(config.online_path.endswith("e0.25/nn_online.npz"))
        self.assertNotIn("gamma", config.online_path)


if __name__ == '__main__':
    unittest.main()
