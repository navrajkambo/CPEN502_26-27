from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass
from fileinput import filename

import matplotlib.pyplot as plt
import numpy as np


class NET(Enum):
    IP = "Input Layer"
    HD = "Hidden Layer"
    OP = "Output Layer"
    WT = "Weight"

class ACTIV(Enum):
    kBinary     = "Binary"
    kBipolar    = "Bipolar"
    kLinear     = "Linear"
    kReLU       = "ReLU"
    kLReLU     = "Leaky ReLU"

class LEARN(Enum):
    kBatch     = "Batch"
    kOnline    = "Online"

class Activation:
    @staticmethod
    def function(x: np.ndarray | float, activation: ACTIV) -> np.ndarray | float:
        if activation == ACTIV.kBinary:
            return Activation.binary_sigmoid(x)
        if activation == ACTIV.kBipolar:
            return Activation.bipolar_sigmoid(x)
        if activation == ACTIV.kReLU:
            return Activation.relu(x)
        if activation == ACTIV.kLReLU:
            return Activation.leakyrelu(x)
        if activation == ACTIV.kLinear:
            return x
        raise ValueError(f"Unknown activation function: {activation}")

    @staticmethod
    def derivative(x: np.ndarray | float, activation: ACTIV) -> np.ndarray | float:
        if activation == ACTIV.kBinary:
            return Activation.deriv_binary_sigmoid(x)
        if activation == ACTIV.kBipolar:
            return Activation.deriv_bipolar_sigmoid(x)
        if activation == ACTIV.kReLU:
            return Activation.deriv_relu(x)
        if activation == ACTIV.kLReLU:
            return Activation.deriv_leakyrelu(x)
        if activation == ACTIV.kLinear:
            return 1
        raise ValueError(f"Unknown activation function: {activation}")

    @staticmethod
    def bipolar_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 2 / (1 + np.exp(-x)) - 1

    @staticmethod
    def deriv_bipolar_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 0.5 * (1 - (Activation.bipolar_sigmoid(x) ** 2))

    @staticmethod
    def binary_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def deriv_binary_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return Activation.binary_sigmoid(x) * (1 - Activation.binary_sigmoid(x))

    @staticmethod
    def relu(x: np.ndarray | float) -> np.ndarray | float:
        conditions = [x <= 0,x > 0] #define conditions
        functions = [ #define corresponding functions (or constants)
            0,  #constant: 0 when x <= 0
            lambda x: x,  #function: x when 1 < x
        ]
        return np.piecewise(x, conditions, functions)

    @staticmethod
    def deriv_relu(x: np.ndarray | float) -> np.ndarray | float:
        conditions = [x <= 0, x > 0]  # define conditions
        functions = [  # define corresponding functions (or constants)
            0,  #constant: 0 when x <= 0
            1,  #function: 1 when 1 < x
        ]
        return np.piecewise(x, conditions, functions)

    @staticmethod
    def leakyrelu(x: np.ndarray | float) -> np.ndarray | float:
        conditions = [x <= 0, x > 0]  # define conditions
        functions = [  # define corresponding functions (or constants)
            lambda x: 0.01*x,  # function: x/100 when x <= 0
            lambda x: x,  # function: x when 1 < x
        ]
        return np.piecewise(x, conditions, functions)

    @staticmethod
    def deriv_leakyrelu(x: np.ndarray | float) -> np.ndarray | float:
        conditions = [x <= 0, x > 0]  # define conditions
        functions = [  # define corresponding functions (or constants)
            0.01,  # constant: 1/100 when x <= 0
            1,  # function: 1 when 1 < x
        ]
        return np.piecewise(x, conditions, functions)
class BaseInterface(ABC):

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def saveWeights(self, filename: str = "weights.npz") -> None:
        pass

    @abstractmethod
    def loadWeights(self, filename: str = "weights.npz") -> None:
        pass

    def plotGraph(self, error_history: list[float]):
        # error_history: list[float], one value per completed epoch
        fig, ax = plt.subplots()
        plt.plot(range(1, len(error_history) + 1), error_history)
        plt.xlabel("Epoch")
        plt.ylabel("Error")
        plt.title("Training error")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        # plt.show()

    def plotNetwork( # Thank you chatGPT
            self,
            showWeights: bool = True,
            decimals: int = 2,
    ):
        sizes = self._layerSizes
        max_nodes = max(sizes)
        bias_y = -(max_nodes - 1) / 2 - 1.5

        fig, ax = plt.subplots(
            figsize=(max(8, 3 * len(sizes)), max(5, max_nodes + 2))
        )

        # Position each layer vertically around y = 0.
        positions = [
            [(layer, (count - 1) / 2 - neuron) for neuron in range(count)]
            for layer, count in enumerate(sizes)
        ]

        max_weight = max(
            float(np.max(np.abs(w))) for w in self.weights
        )
        max_weight = max(max_weight, 1e-12)

        # Connections, including the final bias row of each matrix.
        for layer, weights in enumerate(self.weights):
            sources = positions[layer] + [(layer, bias_y)]
            destinations = positions[layer + 1]

            for i, (x1, y1) in enumerate(sources):
                for j, (x2, y2) in enumerate(destinations):
                    weight = float(weights[i, j])
                    color = (
                        "tab:blue" if weight > 0
                        else "tab:red" if weight < 0
                        else "gray"
                    )

                    ax.plot(
                        [x1, x2], [y1, y2],
                        color=color,
                        linewidth=0.5 + 2 * abs(weight) / max_weight,
                        alpha=0.6,
                        zorder=1,
                    )

                    if showWeights:
                        # Stagger labels along the connections.
                        t = 0.35 + 0.35 * i / max(1, len(sources) - 1)
                        ax.text(
                            x1 + t * (x2 - x1),
                            y1 + t * (y2 - y1),
                            f"{weight:.{decimals}f}",
                            fontsize=7,
                            ha="center",
                            va="center",
                            color=color,
                            bbox=dict(
                                facecolor="white", edgecolor="none",
                                alpha=0.85, pad=0.5,
                            ),
                            zorder=2,
                        )

        # Neurons.
        for layer, layer_positions in enumerate(positions):
            for neuron, (x, y) in enumerate(layer_positions):
                label = (
                    f"x{neuron + 1}" if layer == 0
                    else f"y{neuron + 1}" if layer == len(sizes) - 1
                    else f"h{layer},{neuron + 1}"
                )
                ax.scatter(
                    x, y, s=900, facecolor="white",
                    edgecolor="black", zorder=3,
                )
                ax.text(x, y, label, ha="center", va="center", zorder=4)

            if layer < len(sizes) - 1:
                ax.scatter(
                    layer, bias_y, s=700, facecolor="lightgray",
                    edgecolor="black", zorder=3,
                )
                ax.text(
                    layer, bias_y, "1",
                    ha="center", va="center", zorder=4,
                )

            heading = (
                "Input" if layer == 0
                else "Output" if layer == len(sizes) - 1
                else f"Hidden {layer}"
            )
            ax.text(
                layer, (max_nodes - 1) / 2 + 1,
                heading, ha="center", fontweight="bold",
            )

        ax.set_xlim(-0.4, len(sizes) - 0.6)
        ax.set_ylim(bias_y - 0.7, (max_nodes - 1) / 2 + 1.5)
        ax.set_title("Neural network — blue: positive, red: negative")
        ax.axis("off")
        fig.tight_layout()
        #plt.show()

        return fig, ax

    def plotStatistics(self, trials, successes, failures, epochs, mean, sd,):

        plt.close("all")
        fig, ax = plt.subplots(figsize=(9, 5))

        if successes:
            ax.hist(
                epochs,
                bins="auto",
                color="steelblue",
                edgecolor="white",
                alpha=0.8,
            )

            ax.axvline(
                mean, color="black", linewidth=2,
                label=f"Mean: {mean:.1f}",
            )

            if successes > 1:
                for position in (mean - sd, mean + sd):
                    ax.axvline(
                        position, color="darkorange",
                        linestyle="--", linewidth=1.5,
                    )
                # Legend entry for the two dashed lines.
                ax.plot(
                    [], [], color="darkorange", linestyle="--",
                    label=f"Mean ± SD: {sd:.1f}",
                )

            ax.legend(loc="upper right")

        mean_text = f"{mean:.1f}" if successes else "N/A"
        sd_text = f"{sd:.1f}" if successes > 1 else "N/A"

        ax.text(
            0.02, 0.97,
            f"Successful runs: {successes}/{trials}\n"
            f"Failed runs: {failures}\n"
            f"Mean epochs: {mean_text}\n"
            f"Sample SD: {sd_text}",
            transform=ax.transAxes,
            va="top",
            bbox=dict(facecolor="white", edgecolor="gray", alpha=0.9),
        )

        ax.set(
            xlabel="Completed epochs until convergence",
            ylabel="Number of runs",
            title="XOR convergence across random initializations",
        )
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        plt.show()

    def showPlots(self):
        plt.show()
    # @abstractmethod
    # def loadWeights(self): pass

    # @abstractmethod
    # def saveWeights(self): pass

    # @abstractmethod
    # def trainModel(self): pass
