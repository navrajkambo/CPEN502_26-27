"""Optional GPU arithmetic for sequential replay, with NumPy checkpoint storage.

Existing activation formulas are reused unchanged via NumPy/CuPy ufunc dispatch.
Float64 matches the CPU implementation; a cycle uploads/downloads weights once.
"""
import numpy as np
import os
from pathlib import Path

from BaseInterface import Activation, ACTIV


class CuPyReplay:
    def __init__(self, network):
        # The command runner may not be allowed to write CuPy's default home
        # cache. Keep compiled kernels inside the writable project environment.
        cache = Path(os.environ.setdefault("CUPY_CACHE_DIR", str(
            Path(__file__).resolve().parents[1] / ".venv" / "cupy_kernel_cache")))
        cache.mkdir(parents=True, exist_ok=True)
        # CuPy can initialize its default disk-cache backend at import time,
        # before this adapter is constructed (for example in a test runner).
        # In-memory NVRTC caching avoids that inherited home-directory backend.
        os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError("CuPy replay requires: python -m pip install -r requirements-gpu.txt") from exc
        if any(a not in (ACTIV.kBinary, ACTIV.kBipolar, ACTIV.kLinear) for a in network.activations):
            raise ValueError("CuPy replay supports the existing sigmoid/linear activations; use numpy for ReLU variants")
        self.cp = cp
        self.weights = [cp.asarray(w, dtype=cp.float64) for w in network.weights]
        self.previous = [cp.asarray(w, dtype=cp.float64) for w in network._lastWeights]
        self.activations = network.activations
        self.rate, self.momentum = network.learningRate, network.momentum

    def forward(self, inputs):
        cp = self.cp
        values = [cp.asarray(inputs, dtype=cp.float64)]
        sums = []
        for w, activation in zip(self.weights, self.activations):
            sums.append(w.T @ cp.concatenate((values[-1], cp.ones(1))))
            values.append(Activation.function(sums[-1], activation))
        return values, sums

    def learn(self, x, action, reward, following, done, next_action, gamma):
        cp = self.cp
        target = cp.asarray(reward, dtype=cp.float64)
        if not done:
            next_values = self.forward(following)[0][-1]
            target = target + gamma * (next_values.max() if next_action is None else next_values[next_action])
        values, sums = self.forward(x)
        error = target - values[-1][action]
        deltas = [None] * len(self.weights)
        output_delta = cp.zeros_like(values[-1])
        output_delta[action] = error
        deltas[-1] = output_delta * Activation.derivative(sums[-1], self.activations[-1])
        for i in range(len(self.weights)-2, -1, -1):
            deltas[i] = (self.weights[i+1][:-1] @ deltas[i+1]) * Activation.derivative(sums[i], self.activations[i])
        changes = [self.rate * cp.outer(cp.concatenate((v, cp.ones(1))), delta)
                   for v, delta in zip(values[:-1], deltas)]
        for i, change in enumerate(changes):
            update = change + self.momentum * (self.weights[i] - self.previous[i])
            self.previous[i] = self.weights[i].copy()
            self.weights[i] += update
        return error

    def synchronize(self):
        self.cp.cuda.get_current_stream().synchronize()

    def copy_to_cpu(self, network):
        # Blocking transfer makes the CPU model current before action selection,
        # future replay cycles or checkpoint saving. No CUDA objects enter NPZs.
        weights = [self.cp.asnumpy(w) for w in self.weights]
        previous = [self.cp.asnumpy(w) for w in self.previous]
        if not all(np.isfinite(w).all() for w in weights + previous):
            raise FloatingPointError("GPU replay produced non-finite weights")
        network.weights, network._lastWeights = weights, previous
