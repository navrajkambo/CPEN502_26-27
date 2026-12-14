"""Initialize isolated discount-factor experiments without resetting progress."""
import hashlib
import json
from pathlib import Path

import numpy as np

from LUTInterface import EpsilonSchedule
from NNAgent import NNAgent


def prepare_checkpoint(config, project_root=None):
    if not np.isfinite(config.g) or not 0 <= config.g <= 1:
        raise ValueError("Gamma must be in [0, 1]")
    if config.initialization not in ("random", "pretrained"):
        raise ValueError("initialization must be 'random' or 'pretrained'")
    if type(config.seed) is not int or config.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if config.experiment not in ("gamma", "replay"):
        raise ValueError("experiment must be 'gamma' or 'replay'")
    replay_size = config.replay_n if config.experiment == "replay" else 1
    backend = config.replay_backend if config.experiment == "replay" else "numpy"
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    base = root / "training" / "qlearning-nn-bipolarsigmoid"
    source, destination = base / config.pretrain_path, base / config.online_path
    # Initial random weights depend on seed/architecture, never gamma.
    agent = NNAgent(hiddenNodes=config.layers, seed=config.seed,
                    replay_size=replay_size, replay_backend=backend)
    schedule = EpsilonSchedule(config.e, 7000, EpsilonSchedule.Decay.kLinearPerf, 200, 10)
    if destination.exists():
        agent.loadWeights(destination)
        if (agent.gamma != config.g or agent.network.learningRate != config.n
                or agent.network.momentum != config.m or agent.epsilon_schedule != schedule
                or agent.replay_size != replay_size):
            raise ValueError("Checkpoint settings differ from BotNeuralNet. Use a new experiment folder "
                             "rather than changing settings halfway through a comparison.")
        print(f"Resuming gamma={agent.gamma:g}: {agent.episodes} completed training rounds")
    else:
        if not config.training:
            raise FileNotFoundError(f"Train this gamma before evaluating it: {destination}")
        if config.initialization == "pretrained":
            if not source.is_file():
                raise FileNotFoundError(f"Pretrained starting checkpoint is missing: {source}")
            agent.loadWeights(source)
        # A random run uses the freshly initialized NNAgent directly, without
        # reading any LUT or pretrained checkpoint. Apply parameters after any load.
        agent.gamma = float(config.g)
        agent.network.learningRate = config.n
        agent.network.momentum = config.m
        agent.network._lastWeights = [w.copy() for w in agent.network.weights]
        agent.episodes = 0
        agent.rng = np.random.default_rng(config.seed)
        agent.configure_replay(replay_size, backend, config.seed)
        agent.configure_epsilon(config.e, 7000, EpsilonSchedule.Decay.kLinearPerf, 200, 10)
        agent.saveWeights(destination)
        manifest = {
            "initialization": config.initialization,
            "initialization_seed": config.seed if config.initialization == "random" else None,
            "initial_weights_sha256": hashlib.sha256(b"".join(
                w.tobytes() for w in agent.network.weights)).hexdigest(),
            "starting_checkpoint": str(source.resolve()) if config.initialization == "pretrained" else None,
            "starting_checkpoint_sha256": (hashlib.sha256(source.read_bytes()).hexdigest()
                                           if config.initialization == "pretrained" else None),
            "gamma": config.g, "learning_rate": config.n, "momentum": config.m,
            "experiment": config.experiment, "replay_size": replay_size, "replay_backend": backend,
            "replay_method": "shuffled full recent buffer; sequential TD targets recomputed per update",
            "epsilon_start": config.e, "epsilon_zero_at": 7000,
            "epsilon_schedule": "LinearPerf", "performance_interval": 200,
            "performance_rounds": 10, "exploration_seed": config.seed,
            "planned_training_rounds": 20000, "planned_evaluation_rounds": 20000,
        }
        destination.with_suffix(".experiment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Initialized gamma={agent.gamma:g} with {config.initialization} weights (seed={config.seed})")
    print(f"learning rate={agent.network.learningRate:g}, momentum={agent.network.momentum:g}, "
          f"epsilon={agent.epsilon:g}, gamma={agent.gamma:g}")
    print(f"Replay buffer: {agent.replay_size}; numerical backend: {agent.replay_backend}")
    if config.training:
        agent.warmup_replay()
    print("Metrics:", destination.with_suffix(".csv") if config.training else
          destination.with_name(destination.stem + "_evaluation.csv"))
    return destination
