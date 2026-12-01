import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Event
import unittest
from unittest.mock import patch, PropertyMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from BaseInterface import ACTIV
from LUTInterface import State, EpsilonSchedule, LUTInterface
from NNInterface import Layer
from NNAgent import NNAgent
from bots.CapPeeler.CapPeeler import CapPeeler


class NNAgentTests(unittest.TestCase):
    state = State(220.5, -37, 80, 60)
    next_state = State(620, 140, 70, 50)

    def agent(self, **kwargs):
        return NNAgent(seed=42, hiddenNodes=[Layer(3, ACTIV.kBipolar)], **kwargs)

    def test_td_update_matches_finite_difference_with_frozen_target(self):
        agent = self.agent(momentum=0, learningRate=0.01)
        action, reward = 4, 2.0
        target = reward + agent.gamma * agent.predict(self.next_state).max()
        current = agent.predict(self.state)[action]
        before = [w.copy() for w in agent.network.weights]
        expected = []
        # Numerical loss derivatives verify the whole semi-gradient update,
        # including which state's activations are used and the update sign.
        for weights in agent.network.weights:
            gradient = np.zeros_like(weights)
            for index in np.ndindex(weights.shape):
                original = weights[index]
                weights[index] = original + 1e-6
                plus = 0.5 * (target - agent.predict(self.state)[action]) ** 2
                weights[index] = original - 1e-6
                minus = 0.5 * (target - agent.predict(self.state)[action]) ** 2
                weights[index] = original
                gradient[index] = (plus - minus) / 2e-6
            expected.append(gradient)
        error = agent.update(self.state, action, reward, self.next_state)
        self.assertAlmostEqual(error, target - current)
        for old, grad, actual in zip(before, expected, agent.network.weights):
            np.testing.assert_allclose(actual, old - 0.01 * grad, atol=1e-10)
        other_actions = [0, 1, 2, 3, 5]
        np.testing.assert_array_equal(agent.network.weights[-1][:, other_actions],
                                      before[-1][:, other_actions])

    def test_sarsa_bootstraps_from_selected_next_action(self):
        agent = self.agent()
        values = agent.predict(self.next_state)
        next_action = int(values.argmin())
        current = agent.predict(self.state)[2]
        expected = 3 + agent.gamma * values[next_action] - current
        actual = agent.update(self.state, 2, 3, self.next_state, next_action=next_action)
        self.assertAlmostEqual(actual, expected)

    def test_terminal_update_does_not_bootstrap(self):
        agent = self.agent()
        expected = -100 - agent.predict(self.state)[1]
        with patch.object(agent, "predict", wraps=agent.predict) as predict:
            error = agent.update(self.state, 1, -100, done=True)
        self.assertAlmostEqual(error, expected)
        self.assertEqual(predict.call_count, 1)

    def test_greedy_action_and_seeded_exploration(self):
        a, b = self.agent(epsilon=1), self.agent(epsilon=1)
        for _ in range(20):
            self.assertEqual(a.choose_action(self.state), b.choose_action(self.state))
        before = [w.copy() for w in a.network.weights]
        values = a.predict(self.state)
        self.assertEqual(a.choose_action(self.state, explore=False), int(values.argmax()))
        for old, actual in zip(before, a.network.weights):
            np.testing.assert_array_equal(actual, old)

    def test_checkpoint_resumes_momentum_rng_schedule_and_scaling(self):
        agent = self.agent(momentum=0.7, arena_size=(1200, 900), energy_scale=150)
        agent.configure_epsilon(.8, 1000, EpsilonSchedule.Decay.kLinearPerf)
        agent.episodes = 220
        agent.decay_epsilon()
        agent.update(self.state, 4, 3, self.next_state)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "subfolder" / "agent.npz"
            agent.saveWeights(path)
            restored = self.agent()
            restored.loadWeights(path)
            self.assertEqual(restored.arena_size, (1200, 900))
            self.assertEqual(restored.energy_scale, 150)
            self.assertEqual(restored.episodes, 220)
            self.assertEqual(restored.epsilon, agent.epsilon)
            self.assertEqual(restored.epsilon_schedule, agent.epsilon_schedule)
            for _ in range(10):
                self.assertEqual(agent.choose_action(self.state), restored.choose_action(self.state))
            self.assertEqual(agent.update(self.state, 2, -1, self.next_state),
                             restored.update(self.state, 2, -1, self.next_state))
            for actual, wanted in zip(restored.network.weights, agent.network.weights):
                np.testing.assert_array_equal(actual, wanted)

    def test_invalid_checkpoint_does_not_replace_model(self):
        agent = self.agent()
        before = [w.copy() for w in agent.network.weights]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "agent.npz"
            agent.saveWeights(path)
            with np.load(path) as data:
                corrupt = {key: data[key] for key in data.files}
            corrupt["weight_1"] = np.array([np.nan])
            np.savez(path, **corrupt)
            with self.assertRaises(ValueError):
                agent.loadWeights(path)
        for old, actual in zip(before, agent.network.weights):
            np.testing.assert_array_equal(actual, old)

    def test_invalid_transition_leaves_weights_unchanged(self):
        agent = self.agent()
        before = [w.copy() for w in agent.network.weights]
        for kwargs in ({"action": -1, "reward": 1, "done": True},
                       {"action": 0, "reward": float("nan"), "done": True},
                       {"action": 0, "reward": 1},
                       {"action": 0, "reward": 1, "next_state": self.next_state,
                        "next_action": 6}):
            with self.assertRaises(ValueError):
                agent.update(self.state, **kwargs)
        for old, actual in zip(before, agent.network.weights):
            np.testing.assert_array_equal(actual, old)

    def configured_bot(self, **kwargs):
        with patch.object(CapPeeler.__bases__[0], "__init__", return_value=None), \
                patch.object(CapPeeler, "set_event_priority"):
            return CapPeeler(backend="nn", diagnostics_enabled=False, **kwargs)

    def test_bot_callbacks_train_and_checkpoint_nn(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nn.npz"
            bot = self.configured_bot(table_path=path, seed=42, epsilon_start=0,
                                      epsilon_zero_at_battle=100)
            with patch.object(CapPeeler, "arena_width", new_callable=PropertyMock, return_value=1000), \
                    patch.object(CapPeeler, "arena_height", new_callable=PropertyMock, return_value=800):
                bot.on_round_started(Event(round_number=1))
            self.assertEqual(bot.qtable.arena_size, (1000, 800))
            bot._target = (1, 0, 0, 100, 1)
            bot._bot_internals = Event(radar_turn_rate=0)
            before = [w.copy() for w in bot.qtable.network.weights]
            with patch.object(bot, "_observation", side_effect=[self.state, self.next_state]), \
                    patch.object(bot, "_execute_action"):
                bot.on_tick(Event(turn_number=1))
                bot.on_bullet_hit(Event())
                bot.on_tick(Event(turn_number=6))
            self.assertTrue(any(np.any(a != b) for a, b in zip(before, bot.qtable.network.weights)))
            bot.on_won_round(Event())
            bot.on_round_ended(Event(round_number=1, turn_number=7))
            bot._finish_episode()
            self.assertTrue(path.exists())
            restored = self.configured_bot(table_path=path, training=False)
            checkpoint_before = path.read_bytes()
            training_metrics_before = path.with_suffix('.csv').read_bytes()
            self.assertEqual(restored.qtable.episodes, 1)

            evaluation_path = path.with_name('nn_evaluation.csv')
            self.assertEqual(restored.metrics_path, evaluation_path)
            before = [w.copy() for w in restored.qtable.network.weights]
            restored._target = (1, 0, 0, 100, 1)
            restored._bot_internals = Event(radar_turn_rate=0)
            with patch.object(restored, "_observation", return_value=self.state), \
                    patch.object(restored, "_execute_action"):
                restored.on_tick(Event(turn_number=1))
                restored.on_tick(Event(turn_number=6))
            restored.on_death(Event(turn_number=7))
            restored.on_round_ended(Event(round_number=2, turn_number=7))
            restored._finish_episode()
            for old, actual in zip(before, restored.qtable.network.weights):
                np.testing.assert_array_equal(actual, old)
            self.assertEqual(restored.qtable.episodes, 1)
            self.assertEqual(len(evaluation_path.read_text().splitlines()), 2)
            self.assertEqual(path.read_bytes(), checkpoint_before)
            self.assertEqual(path.with_suffix('.csv').read_bytes(), training_metrics_before)
            # A restarted bot continues evaluation numbering without changing
            # the checkpoint's completed training episode count.
            restarted = self.configured_bot(table_path=path, training=False)
            self.assertEqual(restarted._evaluation_episodes, 1)
            restarted.on_won_round(Event())
            restarted.on_round_ended(Event(round_number=1, turn_number=10))
            restarted._finish_episode()
            lines = evaluation_path.read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[-1].startswith('2,1,win,'))
            self.assertTrue(lines[-1].endswith(',0.0'))
            self.assertEqual(restarted.qtable.episodes, 1)
            self.assertEqual(path.read_bytes(), checkpoint_before)


if __name__ == "__main__":
    unittest.main()
