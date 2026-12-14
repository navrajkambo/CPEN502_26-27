# Experience replay experiments (Question 6c)

Settings are in `BotNeuralNet` in `src/main.py`:

```python
experiment = "replay"
initialization = "pretrained"
seed = 42
g = 0.95
replay_n = 1         # then 10, then 50
replay_backend = "cupy"  # or "numpy" for CPU arithmetic
training = True
```

Run `src/main.py`, reboot CapPeeler in the GUI, and train against Tracker for
20,000 rounds with the same 800 x 600 arena and battle settings. Then set
`training = False`, restart/reboot, and evaluate for 20,000 rounds. Repeat for
the other buffer sizes. Each setting starts from the same saved NN fitted to
the gamma=0.95 LUT (`5-64-64-6/n0.001/m0.0/nn_pretrained.npz`); it does not
continue from the final online gamma experiment. Existing replay
checkpoints resume without resetting their weights, buffer or shuffle RNG.

Files are under the architecture/learning-rate/momentum/epsilon folder:

```text
e0.25/replay/pretrained/seed42/gamma0.95/cupy/replay1/nn_online.npz
e0.25/replay/pretrained/seed42/gamma0.95/cupy/replay10/nn_online.npz
e0.25/replay/pretrained/seed42/gamma0.95/cupy/replay50/nn_online.npz
```

CPU runs use `numpy` in the path, so changing device does not mix histories.
Set `initialization = "random"` only for an additional from-scratch comparison;
those runs also have separate folders.
Training CSVs and separate `_evaluation.csv` files are beside the checkpoints.
The manifest records initialization, initial-weight hash, replay method and n.

## Update rule

Keep the last n raw transitions `(state, action, reward, next_state, done)` in a
bounded deque. Every new transition causes one shuffled pass over the current
buffer. During warm-up there are fewer than n transitions and updates. There is
no additional original update: n=1 is the single-update baseline. Each replay
step recomputes its TD target using weights resulting from preceding steps.
Terminal transitions never bootstrap. A terminal example can remain in the
buffer across a round boundary; its stored terminal flag remains valid.

This version implements replay for off-policy Q-learning. SARSA is supported
only for n=1, since replaying historical next actions is not ordinary on-policy
SARSA. One network is used, as allowed by the assignment.

The checkpoint includes the buffer, its maximum size and a shuffle RNG separate
from the exploration RNG. Older checkpoints load as n=1 with an empty buffer.
Weights/checkpoints remain NumPy arrays, readable without CuPy. Evaluation uses
CPU prediction and performs no replay or checkpoint writes.

## CuPy and performance

The optional GPU path uploads weights once per replay cycle, executes sequential
forward/backpropagation updates on CUDA arrays, then copies the weights back
once so ordinary CPU action selection and saving see the updated model.
It retains float64 and reuses the existing sigmoid/linear activation formulas.
The CPU path supports all existing activations. The GPU path currently supports
binary sigmoid, bipolar sigmoid and linear activations.

Install the optional dependencies into the project interpreter with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

GPU kernels are warmed up before the bot connects to a battle. The network is
small; GPU execution may be slower due to kernel launches and synchronization.
Measure the whole cycle rather than inferring speed from GPU utilization:

```powershell
.\.venv\Scripts\python.exe test/benchmark_replay.py --steps 30 --output "doc/Part 3/replay_benchmark.json"
```

The benchmark uses synthetic transitions and does not modify experiment weights.
It reports mean and 95th-percentile milliseconds per full replay cycle, including
transfers. Check actual battle timing too, especially for n=50. Keep one backend
and the same learning settings across the three comparison runs. Results can
vary across devices due to floating-point rounding, even with the same seed.

On this RTX 4060 laptop, a 30-cycle benchmark measured approximately:

| n | NumPy mean (ms) | CuPy mean (ms) |
|---|---:|---:|
| 1 | 0.52 | 11.55 |
| 10 | 4.58 | 82.41 |
| 50 | 20.16 | 382.74 |

CuPy is enabled in the initial configuration as requested, but NumPy is the
faster choice for this network. These are synthetic timings, not battle results.
Both paths use the same sequential-update algorithm; a single batch update
would change that algorithm. Keep the backend fixed across a comparison.

After saving battle results, generate the comparison figures and summary with:

```powershell
.\.venv\Scripts\python.exe test/plot_replay_comparison.py
```

It reads the initialization, seed, gamma and backend in `src/main.py`, and saves
PNG/PDF figures under `doc/Part 3/comparisons/replay/`.
