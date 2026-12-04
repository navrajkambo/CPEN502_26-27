"""Shared setup used by main.py and the CapPeeler battle process."""
from pathlib import Path

import numpy as np

from BaseInterface import ACTIV
from LUTInterface import EpsilonSchedule
from NNAgent import NNAgent
from NNInterface import Layer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRETRAINED_RELATIVE = Path(
    "training/qlearning-nn-bipolarsigmoid/5-64-64-6/n0.001/m0.0/nn_pretrained.npz")
ONLINE_RELATIVE = Path(
    "training/qlearning-nn-online/5-64-64-6/n0.0001/m0.0/gamma0.95/nn_online.npz")

# These initialize a NEW online experiment. Existing online checkpoints resume
# their saved parameters, exploration schedule, weights and episode count.
LEARNING_RATE = 0.0001
MOMENTUM = 0.0
GAMMA = 0.95
EPSILON_START = 0.10
EPSILON_ZERO_AT = 5000
SEED = 42
TRAINING = True  # False evaluates nn_online.npz greedily without updating it.


def hidden_layers():
    return [Layer(64, ACTIV.kBipolar), Layer(64, ACTIV.kBipolar)]


def prepare_online_checkpoint(project_root=PROJECT_ROOT):
    """Create an online checkpoint once; never overwrite existing progress."""
    root = Path(project_root)
    source = root / PRETRAINED_RELATIVE
    destination = root / ONLINE_RELATIVE
    agent = NNAgent(hiddenNodes=hidden_layers(), seed=SEED)
    if destination.exists():
        # Validate architecture and saved state before starting the Java apps.
        agent.loadWeights(destination)
        print(f"Resuming online checkpoint: {destination}")
    else:
        if not TRAINING:
            raise FileNotFoundError(f"No online checkpoint to evaluate: {destination}")
        if not source.is_file():
            raise FileNotFoundError(f"Best pretrained checkpoint is missing: {source}")
        agent.loadWeights(source)
        # Loading restores the OFFLINE learning settings. Override them only
        # when creating this new experiment, after loading the pretrained net.
        agent.network.learningRate = LEARNING_RATE
        agent.network.momentum = MOMENTUM
        agent.network._lastWeights = [w.copy() for w in agent.network.weights]
        agent.gamma = GAMMA
        agent.episodes = 0
        agent.rng = np.random.default_rng(SEED)
        agent.configure_epsilon(EPSILON_START, EPSILON_ZERO_AT,
                                EpsilonSchedule.Decay.kLinear)
        agent.saveWeights(destination)
        print(f"Initialized online training from: {source}")
        print(f"Online checkpoint: {destination}")
    print(f"Architecture: {agent.network._layerSizes}; completed rounds: {agent.episodes}; "
          f"learning rate: {agent.network.learningRate:g}; momentum: {agent.network.momentum:g}; "
          f"gamma: {agent.gamma:g}; epsilon: {agent.epsilon:g}")
    return destination
