import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import online_training as setup
from NNAgent import NNAgent


class OnlineTrainingSetupTests(unittest.TestCase):
    def test_initialize_and_resume_without_touching_pretrained_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / setup.PRETRAINED_RELATIVE
            pretrained = NNAgent(hiddenNodes=setup.hidden_layers(), seed=7,
                                 learningRate=.001, momentum=.3)
            pretrained.episodes = 123
            pretrained.saveWeights(source)
            original = source.read_bytes()

            destination = setup.prepare_online_checkpoint(root)
            online = NNAgent(hiddenNodes=setup.hidden_layers())
            online.loadWeights(destination)
            self.assertEqual(online.episodes, 0)
            self.assertEqual(online.network.learningRate, setup.LEARNING_RATE)
            self.assertEqual(online.network.momentum, 0)
            self.assertEqual(online.gamma, setup.GAMMA)
            self.assertEqual(online.epsilon, setup.EPSILON_START)
            self.assertEqual(online.epsilon_schedule.value(setup.EPSILON_ZERO_AT), 0)
            for actual, expected in zip(online.network.weights, pretrained.network.weights):
                np.testing.assert_array_equal(actual, expected)

            # Simulate completed online rounds and confirm setup resumes all
            # progress, instead of reseeding from the pretrained checkpoint.
            online.episodes = 300
            online.decay_epsilon()
            online.network.weights[0][0, 0] += .25
            online.saveWeights(destination)
            progress = destination.read_bytes()
            setup.prepare_online_checkpoint(root)
            self.assertEqual(destination.read_bytes(), progress)
            self.assertEqual(source.read_bytes(), original)
            restored = NNAgent(hiddenNodes=setup.hidden_layers())
            restored.loadWeights(destination)
            self.assertEqual(restored.episodes, 300)
            self.assertAlmostEqual(restored.epsilon, .094)

    def test_missing_pretrained_model_does_not_start_random_online_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                setup.prepare_online_checkpoint(root)
            self.assertFalse((root / setup.ONLINE_RELATIVE).exists())


if __name__ == "__main__":
    unittest.main()
