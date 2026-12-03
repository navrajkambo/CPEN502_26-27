import ast
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from NNAgent import NNAgent


class TrainingInterruptTests(unittest.TestCase):
    def test_interrupt_preserves_completed_errors_and_can_save_and_resume(self):
        agent = NNAgent(seed=42)
        net = agent.network
        net._maxEpoch = 10
        net._errorThresh = 0
        net.trainingSet = {"LUT": {(0.2, 0.0, 1.0, 0.8, 0.5): np.ones(6)}}
        net.trainingKey = "LUT"
        forward = net.fwdProp
        calls = 0

        def interrupt_second_epoch():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return forward()

        with patch.object(net, "fwdProp", side_effect=interrupt_second_epoch):
            success, errors = net.trainModel(plot=False, progress_interval=None,
                                             stop_on_interrupt=True)
        self.assertFalse(success)
        self.assertTrue(net.training_interrupted)
        self.assertEqual(len(errors), 1)
        self.assertEqual(net.training_error_history, errors)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "interrupted.npz"
            agent.saveWeights(path)
            net.plotTrainingHistory(path, errors)
            restored = NNAgent()
            restored.loadWeights(path)
            for actual, wanted in zip(restored.network.weights, net.weights):
                np.testing.assert_array_equal(actual, wanted)
            self.assertTrue(path.with_name("interrupted_training.csv").exists())

    def test_interrupt_before_first_epoch_returns_empty_history(self):
        net = NNAgent().network
        net.trainingSet = {"LUT": {(0.2, 0.0, 1.0, 0.8, 0.5): np.ones(6)}}
        net.trainingKey = "LUT"
        with patch.object(net, "fwdProp", side_effect=KeyboardInterrupt):
            success, errors = net.trainModel(plot=False, stop_on_interrupt=True)
        self.assertFalse(success)
        self.assertEqual(errors, [])

    def test_interrupt_still_propagates_without_opt_in(self):
        net = NNAgent().network
        net.trainingSet = {"LUT": {(0.2, 0.0, 1.0, 0.8, 0.5): np.ones(6)}}
        net.trainingKey = "LUT"
        with patch.object(net, "fwdProp", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                net.trainModel(plot=False)

    def test_offline_caller_saves_even_when_no_epoch_completed(self):
        source = Path(__file__).resolve().parents[1] / "src" / "main.py"
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "offline_training")
        agent = Mock()
        agent.network.trainingSet = {"LUT": {}}
        agent.network.trainModel.return_value = (False, [])
        namespace = {"NNAgent": Mock(return_value=agent), "Path": Path,
                     "Layer": Mock(), "ACTIV": Mock(), "print": Mock()}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        with patch.object(Path, "exists", return_value=False):
            namespace["offline_training"]()
        self.assertTrue(agent.network.trainModel.call_args.kwargs["stop_on_interrupt"])
        agent.saveWeights.assert_called_once()
        agent.network.plotTrainingHistory.assert_not_called()

    def test_offline_autosaves_preserve_prior_history_without_duplicates(self):
        source = Path(__file__).resolve().parents[1] / "src" / "main.py"
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "offline_training")
        agent = Mock()
        agent.network.trainingSet = {"LUT": {}}
        errors = [1.0 / i for i in range(1, 2001)]

        def train(**kwargs):
            kwargs["epoch_callback"](100, errors[:100])
            agent.saveWeights.assert_not_called()
            kwargs["epoch_callback"](1000, errors[:1000])
            kwargs["epoch_callback"](2000, errors)
            return False, errors

        agent.network.trainModel.side_effect = train
        with TemporaryDirectory() as directory:
            function.body[0].value = ast.Call(func=ast.Name(id="Path", ctx=ast.Load()),
                                             args=[ast.Constant(directory)], keywords=[])
            module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
            namespace = {"NNAgent": Mock(return_value=agent), "Path": Path, "csv": csv,
                         "Layer": Mock(), "ACTIV": Mock(), "print": Mock()}
            # Determine the configured relative output path without executing main().
            exec(compile(ast.fix_missing_locations(ast.Module(body=function.body[:2], type_ignores=[])),
                         str(source), "exec"), namespace)
            path = namespace["output"]
            path.parent.mkdir(parents=True)
            path.with_name(path.stem + "_training.csv").write_text(
                "epoch,half_total_squared_error\n1,10\n2,5\n")
            exec(compile(module, str(source), "exec"), namespace)
            namespace["offline_training"]()
        self.assertEqual(agent.saveWeights.call_count, 3)
        plots = agent.network.plotTrainingHistory.call_args_list
        self.assertEqual(len(plots), 3)
        self.assertEqual(plots[0].args[1], [10, 5] + errors[:1000])
        self.assertEqual(plots[1].args[1], [10, 5] + errors)
        self.assertEqual(plots[2].args[1], [10, 5] + errors)
        self.assertTrue(all(call.kwargs["append"] is False for call in plots))

    def test_epoch_callback_receives_only_completed_epochs(self):
        net = NNAgent().network
        net.trainingSet = {"LUT": {(0.2, 0.0, 1.0, 0.8, 0.5): np.ones(6)}}
        net.trainingKey = "LUT"
        net._maxEpoch = 2
        net._errorThresh = 0
        snapshots = []
        net.trainModel(plot=False, progress_interval=None,
                       epoch_callback=lambda epoch, errors: snapshots.append((epoch, errors.copy())))
        self.assertEqual([epoch for epoch, errors in snapshots], [1, 2])
        self.assertEqual([len(errors) for epoch, errors in snapshots], [1, 2])


if __name__ == "__main__":
    unittest.main()
