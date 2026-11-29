import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from BaseInterface import ACTIV, LEARN
from LUTInterface import LUTInterface, State
from NNInterface import NeuralNetwork, Layer


class LUTTrainingTests(unittest.TestCase):
    def make_net(self, **kwargs):
        return NeuralNetwork(inputs=5, outputs=6,
                             hiddenNodes=[Layer(8, ACTIV.kBipolar)],
                             activFunc=ACTIV.kLinear, **kwargs)

    def test_all_representatives_match_original_bins_and_targets(self):
        lut = LUTInterface()
        lut.Q[:] = np.arange(lut.Q.size).reshape(lut.Q.shape)
        net = self.make_net()
        net.loadTrainingSet(lut, arena_size=(800, 600))
        self.assertEqual(len(net.trainingSet["LUT"]), 108)
        for inputs, target in net.trainingSet["LUT"].items():
            d, sine, cosine, own, enemy = inputs
            state = State(d * 1000, np.rad2deg(np.arctan2(sine, cosine)),
                          own * 100, enemy * 100)
            np.testing.assert_array_equal(target, lut.Q[state.to_tuple()])
        # Dataset is a snapshot, not a view into the source table.
        lut.Q.fill(-100)
        self.assertTrue(all(np.all(t >= 0) for t in net.trainingSet["LUT"].values()))

    def test_checkpoint_loading_and_per_action_count_filter(self):
        lut = LUTInterface()
        lut.update_counts[0, 0, 0, 0] = 3
        lut.update_counts[1, 0, 0, 0] = [3, 3, 3, 3, 3, 0]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lut.npz"
            lut.saveWeights(path)
            net = self.make_net()
            net.loadTrainingSet(path, arena_size=(800, 600), min_updates=3)
            self.assertEqual(len(net.trainingSet["LUT"]), 1)
            with self.assertRaisesRegex(ValueError, "No LUT states"):
                net.loadTrainingSet(path, arena_size=(800, 600), min_updates=4)

    def test_training_vector_targets_reduces_loss_in_both_modes(self):
        lut = LUTInterface()
        lut.Q[0, 0, 0, 0] = [1, -1, 0.5, -0.5, 0.2, -0.2]
        lut.update_counts[0, 0, 0, 0] = 1
        for mode in LEARN:
            net = self.make_net(learnMode=mode, maxEpoch=100)
            net.loadTrainingSet(lut, arena_size=(800, 600), min_updates=1)
            inputs, target = next(iter(net.trainingSet["LUT"].items()))
            net.inputs = np.array(inputs)
            initial_loss = 0.5 * np.sum((net.fwdProp() - target) ** 2)
            success, errors = net.trainModel(plot=False)
            self.assertTrue(success)
            self.assertLess(errors[-1], initial_loss)
            self.assertEqual(net.trainingKey, "LUT")

    def test_xor_loading_still_works_from_repository_root(self):
        net = NeuralNetwork(maxEpoch=1)
        net.loadTrainingSet(ACTIV.kBinary)
        self.assertEqual(net.trainingKey, "XOR")
        self.assertEqual(len(net.trainingSet["XOR"]), 4)
        _, errors = net.trainModel(plot=False)
        self.assertEqual(len(errors), 1)

    def test_rejects_incompatible_architecture(self):
        with self.assertRaisesRegex(ValueError, "5 inputs and 6 outputs"):
            NeuralNetwork().loadTrainingSet(LUTInterface(), arena_size=(800, 600))


if __name__ == "__main__":
    unittest.main()
