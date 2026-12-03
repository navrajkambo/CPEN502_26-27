from BaseInterface import BaseInterface, Activation, ACTIV, LEARN
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from LUTInterface import LUTInterface, State
import numpy as np
import matplotlib.pyplot as plt
import yaml

@dataclass(frozen=True)
class Layer: # a NN Layer
    neurons: int # number of neurons in the layer
    activation: ACTIV

    def __post_init__(self): # CHATGPT suggested this check
        if (isinstance(self.neurons, bool)
                or not isinstance(self.neurons, (int, np.integer)) or self.neurons < 1):
            raise ValueError("Layer neurons must be a positive integer")
        if not isinstance(self.activation, ACTIV):
            raise ValueError("Layer activation must be an ACTIV value")

class NNInterface(BaseInterface):
    def __init__(self):
        super().__init__()
        self._errorThresh: float = 0.05

        self._layerSizes: list[int]
        self._outputs: np.ndarray

        self.activations: list[ACTIV] # one per hidden layer, followed by output

        self.inputs:        np.ndarray
        self.outputs:       np.ndarray
        self.output:        np.ndarray
        self.nodes:         list[np.ndarray]

        self.weights:   list[np.ndarray]
        self.weightedSum: list[float]

    def loadTrainingSet(self, activation: ACTIV | None = None) -> None:
        activation = self.activations[-1] if activation is None else activation
        if activation == ACTIV.kBinary:
            filename = "BinaryTrainingSet.yaml"
        elif activation == ACTIV.kBipolar:
            filename = "BipolarTrainingSet.yaml"
        else:
            raise ValueError("Choose Binary or Bipolar trainingActivation for the XOR dataset")

        with (Path(__file__).resolve().parent / filename).open(encoding="utf-8") as file:
            data = yaml.safe_load(file)

        self.trainingSet = {}

        for gate_name, rows in data.items():
            self.trainingSet[gate_name] = {
                (row["inputs"]["x1"], row["inputs"]["x2"]): row["outputs"]["y"]
                for row in rows.values()
            }
        self.trainingKey = "XOR"

    def saveWeights(self, filename: str = "weights.npz") -> None:
        data = {
            "layerSizes": np.asarray(self._layerSizes, dtype=int),
            "activations": np.asarray([activation.value for activation in self.activations]),
            **{
                f"weight_{i}": weights
                for i, weights in enumerate(self.weights)
            },
        }

        # Opening the file explicitly preserves the exact filename.
        with open("weights/" + filename + ".nnw", "wb") as file:
            np.savez_compressed(file, **data)

    def loadWeights(self, filename: str = "weights.npz") -> None:
        with np.load(filename, allow_pickle=False) as data:
            saved_sizes = data["layerSizes"].tolist()

            if saved_sizes != self._layerSizes:
                raise ValueError(
                    f"Saved architecture {saved_sizes} does not match "
                    f"this network's architecture {self._layerSizes}"
                )

            if "activations" in data:
                saved_activations = data["activations"].tolist()
                if saved_activations != [activation.value for activation in self.activations]:
                    raise ValueError("Saved activations do not match this network's activations")

            loaded_weights = []

            for i, (n_in, n_out) in enumerate(
                    zip(self._layerSizes[:-1], self._layerSizes[1:])
            ):
                weights = np.array(data[f"weight_{i}"], dtype=float, copy=True)
                expected_shape = (n_in + 1, n_out)

                if weights.shape != expected_shape:
                    raise ValueError(
                        f"Weight {i} has shape {weights.shape}; "
                        f"expected {expected_shape}"
                    )

                if not np.all(np.isfinite(weights)):
                    raise ValueError(f"Weight {i} contains invalid values")

                loaded_weights.append(weights)

        # Replace existing weights only after all matrices pass validation.
        self.weights = loaded_weights
        self._lastWeights = [w.copy() for w in self.weights]

    @abstractmethod
    def initWeights(self, initialWeightRange) -> None:
        pass

    @abstractmethod
    def zeroWeights(self):
        pass

class NeuralNetwork(NNInterface):
    def __init__(self, inputs: int = 2, hiddenNodes: list[Layer] | None = None, outputs: int = 1,
                 learningRate: float = 0.2, momentum: float = 0.0,
                 activFunc: ACTIV = ACTIV.kBinary, learnMode: LEARN = LEARN.kOnline, initialWeightRange: tuple[float, float] = (-0.5, 0.5), maxEpoch: int = 10000):
        super().__init__()

        if hiddenNodes is None:
            hiddenNodes = [Layer(neurons=4, activation=ACTIV.kBinary)]
        if inputs < 2 or outputs < 1 or len(hiddenNodes) < 1:
            raise ValueError(f"inputs ({inputs}), outputs ({outputs}), and hiddenNodes ({hiddenNodes}) must be positive")
        if not all(isinstance(layer, Layer) for layer in hiddenNodes):
            raise TypeError("hiddenNodes must contain Layer instances")
        if not isinstance(activFunc, ACTIV):
            raise ValueError("activFunc must be an ACTIV value for the output layer")

        self.learningRate = learningRate
        self.momentum = momentum
        self.learningMode = learnMode
        self.rng = np.random.default_rng(4)
        self._errorThresh = 0.05
        self._maxEpoch = maxEpoch

        hiddenNeurons = [node.neurons for node in hiddenNodes]

        self._layerSizes = [inputs, *hiddenNeurons, outputs]
        self._outputs = np.array([])
        self._lastWeights: list[np.ndarray]

        self.inputs = np.zeros(inputs)
        self.nodes = [np.zeros(n) for n in hiddenNeurons]
        self.activations = [node.activation for node in hiddenNodes] + [activFunc]
        self.output = np.zeros(outputs)

        # Example: [2, 4, 4, 1] means input -> hidden -> hidden -> output.

        self.weightedSum: list
        self.initialWeightRange = initialWeightRange
        self.initWeights(initialWeightRange)

    def initWeights(self, initialWeightRange: tuple[float, float]) -> None:
        low, high = initialWeightRange
        if low >= high:
            raise ValueError("initialWeightRange must have low < high")

        self.weights = [
            self.rng.uniform(low, high, size=(n_in + 1, n_out))
            for n_in, n_out in zip(self._layerSizes[:-1], self._layerSizes[1:])
        ]
        self._lastWeights = [w.copy() for w in self.weights]

    def zeroWeights(self) -> None:
        for w in self.weights:
            w.fill(0.0)
        for update in self._lastWeights:
            update.fill(0.0)

    def fwdProp(self) -> np.ndarray:
        self.weightedSums = []
        output = self.inputs
        for index, weights in enumerate(self.weights):
            self.weightedSums.append(weights.T @ np.append(output, 1.0))
            output = Activation.function(self.weightedSums[-1], self.activations[index])
            if index < len(self.nodes):
                self.nodes[index] = output
        self.output = output
        return self.output

    def halfTotalSquareError(self):
        error = np.subtract(self._outputs.ravel(), self.expectedOutputs.ravel()).T # vector subtraction
        return 0.5 * np.dot(error,error)

    def backProp(self, target: float | np.ndarray) -> list[np.ndarray]:
        # deltas[i] belongs to the neurons reached by self.weights[i].
        # there should be deltas for each node + the output node
        deltas = [None] * len(self.weights)

        # Output layer: (target - output) * activation derivative
        deltas[-1] = ((np.asarray(target) - self.output)
                      * Activation.derivative(self.weightedSums[-1], self.activations[-1]))

        # Hidden layers in reverse order.
        for layer in range(len(self.weights) - 2, -1, -1):
            # get delta from layer above
            delta = deltas[layer + 1]

            # delete the bias row from weights, and then dot product between weights and delta
            w = np.delete(self.weights[layer + 1], -1, axis=0) #self.weights[layer + 1][:-1, :]
            weighted_error = w @ delta

            # calculate the delta for the next row
            deltas[layer] = weighted_error * Activation.derivative(self.weightedSums[layer], self.activations[layer])

        # Now that every delta uses the original weights, update the weights.
        changes : list[np.ndarray] = []
        for layer, weights in (enumerate(self.weights)):
            # add bias row back into inputs
            previous_input = np.append(self.inputs if layer == 0 else self.nodes[layer-1], 1.0)

            # use outer product (mat mul) to get weight matrix size correct and scalar mult by learning rate
            changes.append(self.learningRate * np.outer(previous_input, deltas[layer]))

        # return changes to be applied later (depending on online or batch mode)
        return changes

    def backPropSequential(self, target: float | np.ndarray) -> None:
        # Reconstruct the current output from the saved forward-pass sum.
        output = Activation.function(self.weightedSums[-1], self.activations[-1])
        target = np.asarray(target, dtype=float).reshape(-1)

        delta = (target - output) * Activation.derivative(self.weightedSums[-1], self.activations[-1])

        # Update the output layer first, then move toward the input.
        for layer in range(len(self.weights) - 1, -1, -1):
            if layer < len(self.weights) - 1:
                # The next layer's weights have ALREADY been updated.
                next_weights = self.weights[layer + 1][:-1, :]
                delta = (next_weights @ delta) * Activation.derivative(self.weightedSums[layer], self.activations[layer])

            previous_output = self.inputs if layer == 0 else self.nodes[layer - 1]

            previous_with_bias = np.append(previous_output, 1.0)

            # Includes the bias-weight update in the final row.
            change = self.learningRate * np.outer(previous_with_bias, delta)
            self.updateWeights(layer, change)

    def updateWeights(self, layer: int, change: np.ndarray) -> None:
        current = self.weights[layer]
        previous_update = current - self._lastWeights[layer]

        update = change + self.momentum * previous_update

        # Save the pre-update weights. A copy prevents shared-array problems.
        self._lastWeights[layer] = current.copy()
        current += update

    def loadTrainingSet(self, filename: str | Path | LUTInterface | ACTIV | None = None, *, arena_size: tuple[float, float] | None = None, energy_scale: float = 100.0, min_updates: int = 0) -> None:
        if filename is None or isinstance(filename, ACTIV):
            super().loadTrainingSet(filename)
            return
        if (isinstance(min_updates, bool) or not isinstance(min_updates, (int, np.integer))
                or min_updates < 0):
            raise ValueError("min_updates must be a nonnegative integer")
        if arena_size is None:
            raise ValueError("Supply arena_size=(width, height) for LUT training")
        # Validate normalization scales using the same encoder as live states.
        State(0, 0, 0, 0).to_normalized_tuple(arena_size, energy_scale)
        diagonal = float(np.hypot(*arena_size))
        if diagonal <= 400:
            raise ValueError("Arena diagonal must exceed 400 for all three LUT distance bins")

        lut = filename if isinstance(filename, LUTInterface) else LUTInterface()
        if not isinstance(filename, LUTInterface):
            lut.loadWeights(filename)
        if lut.Q.shape != (3, 4, 3, 3, 6):
            raise ValueError("Expected LUT shape (3, 4, 3, 3, 6) for the current State encoding")
        if self._layerSizes[0] != 5 or self._layerSizes[-1] != 6:
            raise ValueError("LUT training requires a network with 5 inputs and 6 outputs")
        if not np.all(np.isfinite(lut.Q)):
            raise ValueError("LUT Q-values must be finite")

        distances = (75.0, 275.0, (400.0 + diagonal) / 2)
        bearings = (0.0, -90.0, 180.0, 90.0) # Matches State.bearing_bin order.
        energies = (15.0, 50.0, 85.0)
        rows = {}
        for index in np.ndindex(lut.Q.shape[:-1]):
            if np.any(lut.update_counts[index] < min_updates):
                continue
            d, b, own, enemy = index
            state = State(distances[d], bearings[b], energies[own], energies[enemy])
            inputs = state.to_normalized_tuple(arena_size, energy_scale)
            rows[tuple(inputs)] = lut.Q[index].copy()
        if not rows:
            raise ValueError("No LUT states satisfy min_updates for every action")
        self.trainingSet = {"LUT": rows}
        self.trainingKey = "LUT"

    def plotTrainingHistory(self, weights_path: str | Path,
                            error_history=None, show: bool = False,
                            append: bool = True) -> Path:
        """Append epoch errors to CSV and redraw the complete training curve.

        Call after trainModel, including when it returns success=False.
        History defaults to the most recently completed training run.
        This plots the full static dataset's half sum of squared errors,
        not the live RL TD errors. No network weights are changed.
        Each call appends the supplied run once, continuing epoch numbering.
        Set append=False to replace the history for an intentional fresh run.
        """
        history = getattr(self, "training_error_history", []) if error_history is None else error_history
        values = np.asarray(history, dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("Provide a nonempty error history or run trainModel first")
        if np.any(values < 0):
            raise ValueError("Squared errors cannot be negative")

        path = Path(weights_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image_path = path.with_name(path.stem + "_training.png")
        csv_path = path.with_name(path.stem + "_training.csv")
        header = "epoch,half_total_squared_error"
        previous = np.empty((0, 2))
        existing = append and csv_path.exists() and csv_path.stat().st_size > 0
        if existing:
            with csv_path.open(encoding="utf-8") as stream:
                if stream.readline().strip() != header:
                    raise ValueError(f"Unexpected training CSV header: {csv_path}")
                contents = stream.read().strip()
            if contents:
                previous = np.loadtxt(contents.splitlines(), delimiter=",", ndmin=2)
                if (previous.shape[1] != 2
                        or not np.array_equal(previous[:, 0], np.arange(1, len(previous) + 1))
                        or np.any(previous[:, 1] < 0)):
                    raise ValueError(f"Invalid training CSV history: {csv_path}")
        values = np.concatenate([previous[:, 1], values])
        epochs = np.arange(1, values.size + 1)
        # Replace a complete file so a hard process stop cannot truncate the
        # previous history while a checkpoint's curve is being refreshed.
        temporary_csv = csv_path.with_suffix(csv_path.suffix + ".tmp")
        with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
            np.savetxt(stream, np.column_stack([epochs, values]), delimiter=",",
                       header=header, comments="", fmt=["%d", "%.17g"])
        temporary_csv.replace(csv_path)

        finite = np.isfinite(values)
        reached = finite[-1] and values[-1] <= self._errorThresh
        status = "Error threshold reached" if reached else "Error threshold not reached"
        if not finite.all():
            status += " (non-finite errors recorded)"
        fig, ax = plt.subplots(figsize=(9, 5))
        try:
            ax.plot(epochs, np.where(finite, values, np.nan), label="Training error")
            ax.axhline(self._errorThresh, linestyle="--", color="tab:red",
                       label=f"Threshold: {self._errorThresh:g}")
            # Log scaling makes improvement across orders of magnitude visible.
            if finite.any() and np.all(values[finite] > 0) and self._errorThresh > 0:
                ax.set_yscale("log")
            ax.set(xlabel="Completed epoch", ylabel="Half sum of squared errors (all targets)",
                   title=f"{status}\n{values.size} epochs; final error: {values[-1]:.6g}")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
            fig.tight_layout()
            temporary_image = image_path.with_suffix(image_path.suffix + ".tmp")
            fig.savefig(temporary_image, format="png", dpi=180)
            temporary_image.replace(image_path)
            if show:
                plt.show()
        finally:
            plt.close(fig)
        return image_path

    def trainModel(self, sequentialUpdates: bool = False, plot: bool = True, interactive: bool = False, trainingActivation: ACTIV | None = None,
                   plot_path: str | Path | None = None,
                   progress_interval: int | None = 100,
                   stop_on_interrupt: bool = False,
                   epoch_callback=None) -> tuple[bool, list[float]]:
        """With stop_on_interrupt=True, Ctrl+C returns early so callers can save.

        Weights include any updates in a partially completed epoch. The error
        history contains only fully evaluated epochs. A second Ctrl+C during
        the caller's save/plot steps is not handled here.
        epoch_callback(epoch, errors) runs after each completed epoch, and can
        periodically save checkpoints. Treat the error list as read-only.
        """
        if progress_interval is not None and (
                isinstance(progress_interval, bool)
                or not isinstance(progress_interval, (int, np.integer))
                or progress_interval < 1):
            raise ValueError("progress_interval must be a positive integer or None")
        if trainingActivation is not None or not hasattr(self, "trainingSet"):
            self.loadTrainingSet(trainingActivation)
        samples = self.trainingSet[self.trainingKey]
        error: list[float] = []
        success = False
        progress_width = 0

        if sequentialUpdates and self.learningMode != LEARN.kOnline:
            raise ValueError("Sequential layer updates require online mode")

        self.training_interrupted = False
        try:
            for epoch in range(1, self._maxEpoch + 1):
                self.expectedOutputs = np.array([])
                self._outputs = np.array([])
                avg_change = []
                for ip,op in samples.items():
                    # set inputs and expected outputs
                    self.inputs = np.array(ip) # set inputs
                    self.expectedOutputs = np.append(self.expectedOutputs, op)

                    # do forward propagation once for input set and compute error
                    self._outputs = np.append(self._outputs, self.fwdProp())
                    d = self.halfTotalSquareError()

                    # apply back propagation to online learning mode
                    if sequentialUpdates:
                        self.backPropSequential(target=op)
                    else:
                        # do back propagation step
                        changes = self.backProp(target=op)
                        if self.learningMode == LEARN.kOnline:
                            for layer, change in enumerate(changes):
                                self.updateWeights(layer, change)
                        else:
                            avg_change.append(changes)
                        # self.weights = [w + dw for w, dw in zip(self.weights, avg_change.pop())]

                if self.learningMode == LEARN.kBatch:
                    for layer, layer_changes in enumerate(zip(*avg_change)):
                        change = np.mean(layer_changes, axis=0)
                        self.updateWeights(layer, change)

                # do forward propagation again
                predictions = []
                self.expectedOutputs = np.array([])
                for ip,op in samples.items():
                    # set inputs and expected outputs
                    self.inputs = np.array(ip)  # set inputs
                    self.expectedOutputs = np.append(self.expectedOutputs, op)
                    predictions.append(self.fwdProp())

                # compute error
                self._outputs = np.asarray(predictions)
                error.append(self.halfTotalSquareError())

                if epoch_callback is not None:
                    epoch_callback(epoch, error)

                finished = error[-1] <= self._errorThresh or epoch == self._maxEpoch
                if progress_interval is not None and (epoch % progress_interval == 0 or finished):
                    message = f"Epoch {epoch}/{self._maxEpoch} | Error: {error[-1]:.8g} | Threshold: {self._errorThresh:g}"
                    progress_width = max(progress_width, len(message))
                    # Return to column zero and pad to clear a longer prior update.
                    print("\r" + message.ljust(progress_width), end="\n" if finished else "", flush=True)

                if error[-1] <= self._errorThresh:
                    success = True
                    break

        except KeyboardInterrupt:
            if not stop_on_interrupt:
                raise
            self.training_interrupted = True
            print("\nTraining interrupted. Returning current weights and completed-epoch errors for saving.", flush=True)

        self.training_error_history = error.copy()
        if plot_path is not None and error:
            self.plotTrainingHistory(plot_path, show=plot)
        if interactive:
            print(f"Completed {len(error)} epochs; final error: {error[-1] if error else 'not yet measured'}")
        if plot and plot_path is None and error:
            self.plotGraph(error)
            self.plotNetwork()
            self.showPlots()
        if interactive:
            option = input("Save weights? [Y/n]")
            if option == "Y" or option == "y":
                filename = input("Enter file name: ")
                self.saveWeights(filename)
                print(f"{filename}.nnw saved, exiting...")
            elif option == "N" or option == "n":
                print("Training finished, exiting...")
            else:
                print("Invalid option, exiting...")

        return (success, error)

    def avgTrain(self, trials: int = 100, plot: bool = True, seed: int | None = None, trainingActivation: ACTIV | None = None,
                 progress_interval: int | None = None):
        if trials < 1:
            raise ValueError("trials must be at least 1")

        # Optional seed makes the whole experiment repeatable.
        experiment_rng = np.random.default_rng(seed)
        epochs = []
        trial_seeds = []

        for i in range(trials):
            trial_seed = int(experiment_rng.integers(0, 2 ** 32))
            trial_seeds.append(trial_seed)

            # Start a fresh model, including zeroed momentum history.
            self.rng = np.random.default_rng(trial_seed)
            self.initWeights(self.initialWeightRange)
            seq = (self.learningMode == LEARN.kOnline)
            success, loss = self.trainModel(sequentialUpdates = seq, plot = False, interactive = False, trainingActivation=trainingActivation,
                                           progress_interval=progress_interval)
            print(f"Trained model {i}")
            if success:
                epochs.append(len(loss))


        epochs = np.asarray(epochs, dtype=int)
        successes = len(epochs)
        failures = trials - successes

        mean = float(np.mean(epochs)) if successes else float("nan")
        sd = float(np.std(epochs, ddof=1)) if successes > 1 else float("nan")

        if plot:
            self.plotStatistics(epochs, successes, failures, epochs, mean, sd)

        return {
            "epochs": epochs,
            "mean": mean,
            "sd": sd,
            "successes": successes,
            "failures": failures,
            "seeds": trial_seeds,
        }






