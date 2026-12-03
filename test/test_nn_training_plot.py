import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from NNInterface import NeuralNetwork


class TrainingPlotTests(unittest.TestCase):
    def test_saves_plot_and_exact_history_when_threshold_is_not_reached(self):
        net = NeuralNetwork(maxEpoch=2)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "nested" / "pretrained.npz"
            success, errors = net.trainModel(plot=False, plot_path=checkpoint)
            self.assertFalse(success)
            self.assertEqual(net.training_error_history, errors)
            image_path = checkpoint.with_name("pretrained_training.png")
            self.assertTrue(image_path.is_file())
            self.assertEqual(image_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            csv_path = checkpoint.with_name("pretrained_training.csv")
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
            np.testing.assert_array_equal(data[:, 0], [1, 2])
            np.testing.assert_array_equal(data[:, 1], errors)
            self.assertFalse(checkpoint.exists()) # plotting does not write model weights
            self.assertEqual(plt.get_fignums(), [])

    def test_explicit_history_can_be_plotted_after_training(self):
        net = NeuralNetwork()
        before = [w.copy() for w in net.weights]
        with TemporaryDirectory() as directory:
            output = net.plotTrainingHistory(Path(directory) / "model.npz", [5, 1, 0.01])
            self.assertTrue(output.is_file())
        for old, actual in zip(before, net.weights):
            np.testing.assert_array_equal(actual, old)

    def test_empty_history_explains_requirement(self):
        with self.assertRaisesRegex(ValueError, "nonempty error history"):
            NeuralNetwork().plotTrainingHistory("unused.npz")

    def test_interrupted_csv_write_preserves_previous_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            net = NeuralNetwork()
            image = net.plotTrainingHistory(path, [5, 2])
            csv_path = path.with_name("model_training.csv")
            old_csv, old_image = csv_path.read_bytes(), image.read_bytes()

            def interrupted_write(stream, *args, **kwargs):
                stream.write("incomplete")
                raise KeyboardInterrupt

            with patch("NNInterface.np.savetxt", side_effect=interrupted_write):
                with self.assertRaises(KeyboardInterrupt):
                    net.plotTrainingHistory(path, [1])
            self.assertEqual(csv_path.read_bytes(), old_csv)
            self.assertEqual(image.read_bytes(), old_image)

    def test_interrupted_plot_write_preserves_previous_image(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            net = NeuralNetwork()
            image = net.plotTrainingHistory(path, [5, 2])
            old_image = image.read_bytes()
            with patch("matplotlib.figure.Figure.savefig", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    net.plotTrainingHistory(path, [1])
            self.assertEqual(image.read_bytes(), old_image)
            self.assertEqual(plt.get_fignums(), [])

    def test_resumed_run_appends_csv_and_plots_both_runs(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            NeuralNetwork().plotTrainingHistory(checkpoint, [10, 5])
            csv_path = checkpoint.with_name("model_training.csv")
            prefix = csv_path.read_bytes()
            # Use a fresh network to model restarting the Python process.
            fig, ax = plt.subplots()
            with patch("NNInterface.plt.subplots", return_value=(fig, ax)), \
                    patch.object(ax, "plot", wraps=ax.plot) as plot:
                NeuralNetwork().plotTrainingHistory(checkpoint, [3, 1, 0.01])
                x, y = plot.call_args.args
                np.testing.assert_array_equal(x, [1, 2, 3, 4, 5])
                np.testing.assert_array_equal(y, [10, 5, 3, 1, 0.01])
                self.assertIn("5 epochs", ax.get_title())
            self.assertTrue(csv_path.read_bytes().startswith(prefix))
            self.assertEqual(csv_path.read_text().count("epoch,half_total_squared_error"), 1)
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
            np.testing.assert_array_equal(data[:, 0], [1, 2, 3, 4, 5])
            np.testing.assert_array_equal(data[:, 1], [10, 5, 3, 1, 0.01])

    def test_explicit_fresh_run_replaces_history(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            net = NeuralNetwork()
            net.plotTrainingHistory(checkpoint, [10, 5])
            net.plotTrainingHistory(checkpoint, [2], append=False)
            data = np.loadtxt(checkpoint.with_name("model_training.csv"),
                              delimiter=",", skiprows=1, ndmin=2)
            np.testing.assert_array_equal(data, [[1, 2]])

    def test_invalid_existing_csv_is_preserved(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            csv_path = checkpoint.with_name("model_training.csv")
            csv_path.write_text("epoch,half_total_squared_error\n1,5\n1,4\n")
            before = csv_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Invalid training CSV"):
                NeuralNetwork().plotTrainingHistory(checkpoint, [3])
            self.assertEqual(csv_path.read_bytes(), before)

    def test_zero_and_nonfinite_errors_can_be_reported(self):
        with TemporaryDirectory() as directory:
            net = NeuralNetwork()
            for history in ([1, 0], [1, float("inf")], [float("nan")]):
                output = net.plotTrainingHistory(Path(directory) / "model.npz", history)
                self.assertTrue(output.is_file())
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
