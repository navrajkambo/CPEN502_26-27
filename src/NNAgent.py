"""Online TD control using the Part 1 backpropagation network."""
import copy
from collections import deque
import json
from pathlib import Path
import time

import numpy as np

from BaseInterface import BaseInterface, ACTIV
from LUTInterface import Action, EpsilonSchedule, State
from NNInterface import Layer, NeuralNetwork


class NNAgent(BaseInterface):
    def __init__(self, arena_size=(800, 600), energy_scale=100.0,
                 gamma=0.95, epsilon=1.0, seed=None,
                 learningRate=0.01, momentum=0.0, hiddenNodes=None, maxEpoch=10000,
                 network: NeuralNetwork | None = None,
                 replay_size: int = 1, replay_backend: str = "numpy"):
        super().__init__()
        if not 0 <= gamma <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("gamma and epsilon must be in [0, 1]")
        self.energy_scale = float(energy_scale)
        self.set_arena_size(arena_size)
        self.gamma, self.epsilon = float(gamma), float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.network = network if network is not None else NeuralNetwork(
            inputs=5, outputs=len(Action),
            hiddenNodes=hiddenNodes if hiddenNodes is not None else [Layer(32, ACTIV.kBipolar)],
            activFunc=ACTIV.kLinear, learningRate=learningRate, momentum=momentum, maxEpoch=maxEpoch)
        if (self.network._layerSizes[0] != 5 or self.network._layerSizes[-1] != len(Action)
                or self.network.activations[-1] != ACTIV.kLinear):
            raise ValueError("NNAgent requires 5 inputs and 6 linear outputs")
        if (not np.isfinite([self.network.learningRate, self.network.momentum]).all()
                or self.network.learningRate <= 0 or not 0 <= self.network.momentum < 1):
            raise ValueError("Learning rate must be positive and momentum must be in [0, 1)")
        if network is None:
            self.network.rng = np.random.default_rng(seed)
            self.network.initWeights(self.network.initialWeightRange)
        self.episodes = 0
        self.epsilon_schedule = None
        self.configure_replay(replay_size, replay_backend, seed)

    def configure_replay(self, size=1, backend="numpy", seed=None):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("replay_size must be a positive integer")
        if backend not in ("numpy", "cupy"):
            raise ValueError("replay_backend must be 'numpy' or 'cupy'")
        self.replay_size = int(size)
        self.replay_backend = backend
        self.replay_buffer = deque(maxlen=self.replay_size)
        # Shuffling must not consume the exploration RNG's sequence.
        self.replay_rng = np.random.default_rng(seed)
        self.last_replay_updates = 0
        self.last_replay_seconds = 0.0

    def warmup_replay(self):
        """Compile GPU kernels before connecting to the battle; preserve weights."""
        if self.replay_backend == "cupy":
            from CuPyReplay import CuPyReplay
            gpu = CuPyReplay(self.network)
            x = State(100, 0, 100, 100).to_normalized_tuple(self.arena_size, self.energy_scale)
            gpu.learn(x, 0, 0.0, x, False, None, self.gamma)
            gpu.learn(x, 0, 0.0, None, True, None, self.gamma)
            gpu.synchronize()

    def set_arena_size(self, arena_size):
        if len(arena_size) != 2:
            raise ValueError("arena_size must contain width and height")
        State(0, 0, 0, 0).to_normalized_tuple(arena_size, self.energy_scale)
        self.arena_size = tuple(float(size) for size in arena_size)

    def predict(self, state: State) -> np.ndarray:
        self.network.inputs = state.to_normalized_tuple(self.arena_size, self.energy_scale)
        values = self.network.fwdProp().copy()
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("Network Q-values are not finite; check training parameters")
        return values

    def choose_action(self, state: State, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(Action)))
        values = self.predict(state)
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    @staticmethod
    def _check_action(action):
        if (isinstance(action, bool) or not isinstance(action, (int, np.integer))
                or not 0 <= action < len(Action)):
            raise ValueError("Action must be an integer in [0, 5]")

    def update(self, state: State, action: Action | int, reward: float,
               next_state: State | None = None, done: bool = False,
               next_action: Action | int | None = None) -> float:
        """Store a transition and learn once from each of the last n transitions.

        Shuffled, sequential updates; targets are recomputed after every update.
        n=1 is the original algorithm. Returns the newest transition's TD error
        when it was replayed, which may follow updates from older transitions.
        """
        self._check_action(action)
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")
        if not done and next_state is None:
            raise ValueError("next_state is required for a non-terminal update")
        if next_action is not None:
            self._check_action(next_action)
            if self.replay_size > 1:
                raise ValueError("Replay with n>1 requires Q-learning (next_action=None)")
        state.to_normalized_tuple(self.arena_size, self.energy_scale)
        if not done:
            next_state.to_normalized_tuple(self.arena_size, self.energy_scale)
        transition = (state, int(action), float(reward), None if done else next_state,
                      bool(done), None if next_action is None else int(next_action))
        started = time.perf_counter()
        gpu = None
        if self.replay_backend == "cupy":
            from CuPyReplay import CuPyReplay
            # Upload weights once for the whole replay cycle, not per example.
            gpu = CuPyReplay(self.network)
        self.replay_buffer.append(transition)
        count = len(self.replay_buffer)
        order = self.replay_rng.permutation(count) if count > 1 else [0]
        newest_error = None
        for i in order:
            s, a, r, following, terminal, following_action = self.replay_buffer[int(i)]
            if gpu is None:
                error = self._learn_transition(s, a, r, following, terminal, following_action)
            else:
                x = s.to_normalized_tuple(self.arena_size, self.energy_scale)
                xp = None if terminal else following.to_normalized_tuple(self.arena_size, self.energy_scale)
                error = gpu.learn(x, a, r, xp, terminal, following_action, self.gamma)
            if i == count - 1:
                newest_error = error
        if gpu is not None:
            gpu.copy_to_cpu(self.network)
            newest_error = float(newest_error.item())
        self.last_replay_updates = count
        self.last_replay_seconds = time.perf_counter() - started
        return newest_error

    def _learn_transition(self, state, action, reward, next_state, done, next_action):
        """Existing CPU semi-gradient step; called n times by replay."""
        target = float(reward)
        if not done:
            if next_action is not None:
                self._check_action(next_action)
            next_values = self.predict(next_state)
            bootstrap = next_values.max() if next_action is None else next_values[next_action]
            target += self.gamma * float(bootstrap)

        # This MUST be the last forward pass before backprop: the network
        # caches the activations for the current state, not the next state.
        current_values = self.predict(state)
        td_error = float(target - current_values[action])
        targets = current_values.copy()
        targets[action] = target
        # backProp already includes the learning rate and the TD error.
        # Compute every layer's gradient before updating any weights.
        changes = self.network.backProp(targets)
        for layer, change in enumerate(changes):
            self.network.updateWeights(layer, change)
        return td_error

    def configure_epsilon(self, start, zero_at_battle,
                          mode=EpsilonSchedule.Decay.kLinear,
                          perf_interval=200, perf_rounds=10):
        self.epsilon_schedule = EpsilonSchedule(start, zero_at_battle, mode,
                                                perf_interval, perf_rounds)
        self.decay_epsilon()

    def decay_epsilon(self):
        if self.epsilon_schedule is not None:
            self.epsilon = self.epsilon_schedule.value(self.episodes)

    def saveWeights(self, filename="nn_agent.npz"):
        """Save the exact requested path, including state needed to resume."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        schedule = self.epsilon_schedule
        metadata = {
            "version": 1, "arena_size": self.arena_size,
            "energy_scale": self.energy_scale, "gamma": self.gamma,
            "epsilon": self.epsilon, "episodes": self.episodes,
            "learningRate": self.network.learningRate, "momentum": self.network.momentum,
            "actions": [action.name for action in Action],
            "rng": self.rng.bit_generator.state,
            "replay_size": self.replay_size,
            "replay_backend": self.replay_backend,
            "replay_rng": self.replay_rng.bit_generator.state,
            "schedule": None if schedule is None else {
                "start": schedule.start, "zero_at_battle": schedule.zero_at_battle,
                "mode": schedule.mode.value, "perf_interval": schedule.perf_interval,
                "perf_rounds": schedule.perf_rounds},
        }
        data = {
            "metadata": json.dumps(metadata),
            "layerSizes": np.asarray(self.network._layerSizes),
            "activations": np.asarray([a.value for a in self.network.activations]),
            **{f"weight_{i}": w for i, w in enumerate(self.network.weights)},
            **{f"last_weight_{i}": w for i, w in enumerate(self.network._lastWeights)},
        }
        transitions = list(self.replay_buffer)
        def values(state):
            return (state.distance, state.bearing, state.own_energy, state.enemy_energy)
        data.update(
            replay_states=np.asarray([values(t[0]) for t in transitions], dtype=float).reshape(-1, 4),
            replay_actions=np.asarray([t[1] for t in transitions], dtype=np.int64),
            replay_rewards=np.asarray([t[2] for t in transitions], dtype=float),
            replay_next_states=np.asarray([values(t[3]) if t[3] is not None else (0, 0, 0, 0)
                                           for t in transitions], dtype=float).reshape(-1, 4),
            replay_done=np.asarray([t[4] for t in transitions], dtype=bool),
            replay_next_actions=np.asarray([-1 if t[5] is None else t[5] for t in transitions], dtype=np.int64),
        )
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **data)
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * 2 ** attempt)

    def loadWeights(self, filename="nn_agent.npz"):
        # Validate everything on temporary objects before replacing live state.
        with np.load(filename, allow_pickle=False) as data:
            if "metadata" not in data:
                raise ValueError("Expected an NNAgent checkpoint; use network.loadWeights for pretrained NN weights")
            meta = json.loads(str(data["metadata"].item()))
            if meta["version"] != 1 or meta["actions"] != [a.name for a in Action]:
                raise ValueError("Incompatible checkpoint version or action ordering")
            if (data["layerSizes"].tolist() != self.network._layerSizes
                    or data["activations"].tolist() != [a.value for a in self.network.activations]):
                raise ValueError(
                    f"Saved architecture {data['layerSizes'].tolist()} with activations "
                    f"{data['activations'].tolist()} does not match configured architecture "
                    f"{self.network._layerSizes} with activations "
                    f"{[a.value for a in self.network.activations]}. "
                    "Set nn_hidden_nodes to match the checkpoint."
                )
            if (not np.isfinite([meta["learningRate"], meta["momentum"]]).all()
                    or meta["learningRate"] <= 0 or not 0 <= meta["momentum"] < 1
                    or type(meta["episodes"]) is not int or meta["episodes"] < 0):
                raise ValueError("Invalid saved training parameters")
            candidate = NNAgent(arena_size=meta["arena_size"], energy_scale=meta["energy_scale"],
                                gamma=meta["gamma"], epsilon=meta["epsilon"],
                                network=copy.deepcopy(self.network),
                                replay_size=meta.get("replay_size", 1),
                                replay_backend=self.replay_backend)
            for i, weights in enumerate(candidate.network.weights):
                for key, destination in ((f"weight_{i}", candidate.network.weights),
                                         (f"last_weight_{i}", candidate.network._lastWeights)):
                    saved = np.array(data[key], dtype=float, copy=True)
                    if saved.shape != weights.shape or not np.isfinite(saved).all():
                        raise ValueError(f"Invalid saved matrix: {key}")
                    destination[i] = saved
            schedule = meta["schedule"]
            if schedule is not None:
                candidate.epsilon_schedule = EpsilonSchedule(
                    schedule["start"], schedule["zero_at_battle"],
                    EpsilonSchedule.Decay(schedule["mode"]),
                    schedule["perf_interval"], schedule["perf_rounds"])
            candidate.rng.bit_generator.state = meta["rng"]
            candidate.episodes = meta["episodes"]
            candidate.network.learningRate = meta["learningRate"]
            candidate.network.momentum = meta["momentum"]
            if "replay_size" in meta:
                states = np.asarray(data["replay_states"], dtype=float)
                following = np.asarray(data["replay_next_states"], dtype=float)
                actions = data["replay_actions"]
                rewards = np.asarray(data["replay_rewards"], dtype=float)
                done = data["replay_done"]
                next_actions = data["replay_next_actions"]
                n = len(rewards)
                if (n > candidate.replay_size or states.shape != (n, 4) or following.shape != (n, 4)
                        or any(a.shape != (n,) for a in (actions, rewards, done, next_actions))
                        or not np.isfinite(states).all() or not np.isfinite(following).all()
                        or not np.isfinite(rewards).all() or done.dtype.kind != 'b'
                        or actions.dtype.kind not in 'iu' or next_actions.dtype.kind not in 'iu'
                        or np.any((actions < 0) | (actions >= len(Action)))
                        or np.any((next_actions < -1) | (next_actions >= len(Action)))
                        or (candidate.replay_size > 1 and np.any(next_actions != -1))):
                    raise ValueError("Invalid saved replay buffer")
                for s, a, r, sp, terminal, ap in zip(states, actions, rewards, following, done, next_actions):
                    candidate.replay_buffer.append((State(*s), int(a), float(r),
                        None if terminal else State(*sp), bool(terminal), None if ap == -1 else int(ap)))
                candidate.replay_rng.bit_generator.state = meta["replay_rng"]
        self.__dict__.update(candidate.__dict__)
