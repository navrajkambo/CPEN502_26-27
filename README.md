# CPEN502_26-27
This repository holds my assignments for UBC CPEN 502 (2026-2027)

## Class Notes
Notes can be found here (https://web.goodnotes.com/s/AgloNWNQU60CJx8UtehWLr#page-1)
## RoboCode
https://robocode.dev

## RoboCode Royal Install
### Java
Install java jdk (v11 or greater) (https://www.oracle.com/java/technologies/downloads/#jdk27-windows)
### RoboCode
From GitHub releases (https://github.com/robocode-dev/tank-royale/releases)
1) download gui jar (https://github.com/robocode-dev/tank-royale/releases/download/v1.4.0/robocode-tankroyale-gui-1.4.0.jar)
2) download server jar (https://github.com/robocode-dev/tank-royale/releases/download/v1.4.0/robocode-tankroyale-server-1.4.0.jar)
2) install python version (in venv) `python -m pip install robocode-tank-royale==1.4.0`
### Robo Tanks
Install Tanks such as Tracker, Test, Straffer, etc. (from CPEN 502 (https://canvas.ubc.ca))

## Part 3: neural-network TD learning

`src/bots/CapPeeler/CapPeeler.py` now launches with `backend="nn"`.
The five continuous inputs are normalized distance, sine/cosine of bearing,
own energy and enemy energy. Six linear outputs estimate the action Q-values.
Arena dimensions are read from the running game at each round start.

The default NN has one 32-neuron bipolar hidden layer, learning rate 0.01,
momentum 0, and discount 0.95. Adjust `nn_hidden_nodes`, `nn_learning_rate`,
and `nn_momentum` in the bot constructor to tune training. Each action interval
produces one TD update; it does not run the static dataset training loop.
`algorithm=LUTInterface.Algorithm.kQLearning` uses the maximum next-state value;
`kSarsa` uses the next action actually chosen. The rewards and action timing
are shared with the LUT bot.

The NN checkpoint and metrics default to `training/cappeeler_nn.npz` and
`training/cappeeler_nn.csv`. A checkpoint resumes weights, momentum history,
learning rate, discount, epsilon schedule, episode count, normalization scales,
and action-selection RNG state. Saved learning rate and momentum take precedence
over constructor values on resume; the bot's explicit epsilon schedule parameters
can override the saved schedule. Configure the same hidden layers when loading.
`training=False` selects greedy actions and disables learning and checkpoint writes.

Evaluation rounds append to a separate `<checkpoint stem>_evaluation.csv` beside
the checkpoint. It contains the same outcome, reward, turns, actions and epsilon
columns as training metrics; epsilon is recorded as zero because evaluation is
greedy. Its `episode` column counts evaluation rounds independently, continuing
from the existing CSV when the bot restarts. The training CSV is untouched.
At game end, the existing performance plotter also opens the evaluation results.

To run the Part 2 LUT, set `backend="lut"` and remove the explicit `table_path`
argument (or set it to `training/cappeeler.npz`). The constructor still defaults
to LUT mode for existing callers; `main()` explicitly selects NN mode. Keep NN
and LUT checkpoint paths distinct.

### Optional LUT pretraining

Run this Python example from `src`, using the arena dimensions from your battles:

```python
from NNAgent import NNAgent

agent = NNAgent(arena_size=(800, 600), learningRate=0.01, seed=42)
agent.network.loadTrainingSet(
    "../training/cappeeler.npz",
    arena_size=agent.arena_size,
    energy_scale=agent.energy_scale,
    min_updates=1,
)
success, errors = agent.network.trainModel(plot=True)
agent.saveWeights("../training/cappeeler_nn.npz")
agent.network.plotTrainingHistory("../training/cappeeler_nn.npz", errors, show=True)
```

`plotTrainingHistory` saves `cappeeler_nn_training.png` and
`cappeeler_nn_training.csv` beside the weights, even when training does not
reach the error threshold. It plots the half sum of squared errors over the
entire static training set, with the stopping threshold marked. If called on
the same network after training, the `errors` argument can be omitted. To save
automatically at training completion without opening a window, use
`agent.network.trainModel(plot=False, plot_path="../training/cappeeler_nn.npz")`.
The plot path determines the output folder/name; that call does not save weights.
History from an earlier run cannot be reconstructed from weights alone; retain
the returned errors or the saved CSV. By default each call appends the supplied
run's errors to the existing CSV, continues epoch numbering, and regenerates the
PNG using all past and new data. Call it once per training run (using both
`plot_path` and a separate plotting call would append the run twice). For an
intentional fresh run, use `plotTrainingHistory(path, errors, append=False)` or
choose a new checkpoint filename.

`offline_training()` in `src/main.py` autosaves weights, cumulative epoch CSV,
and the plot every 1,000 completed epochs (`autosave_interval`). A caught Ctrl+C
also saves current weights and all completed errors before returning. PyCharm's
first Debug Stop click normally sends this soft interrupt; allow saving to
finish rather than clicking Stop again. If the debugger forcibly terminates
Python, only the latest successful autosave is available. CSV and PNG files are
replaced using complete temporary files to preserve previous versions if writing
is interrupted. Restart the debug session after code changes to enable this.

This replaces the specified NN checkpoint with the pretrained model. Use a new
filename if retaining an earlier run. `min_updates` requires every action in a
retained state to meet that count. Set it to zero to include all entries, including
untouched values or checkpoints without historical counts. The loader uses
representative measurements for each LUT bin; it cannot recover the original
continuous observations. Live NN learning uses actual observations without bins.

For an existing Part 1 neural-network weights file, use
`agent.network.loadWeights(path)` followed by `agent.saveWeights(new_path)` to
create an agent checkpoint. Network architecture and activation types must match.
