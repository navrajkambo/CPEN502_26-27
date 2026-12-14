from NNInterface import NeuralNetwork, Layer
from BaseInterface import ACTIV, LEARN
from LUTInterface import LUTInterface
from robocode import RoboCode
import time
import atexit
import csv
from pathlib import Path
from NNAgent import NNAgent

# Binary Activation function for 2-4-1 network
# myNet = NeuralNetwork(hiddenNodes=[Layer(4, ACTIV.kBipolar)], maxEpoch=50000, activFunc=ACTIV.kBipolar, learnMode=LEARN.kBatch, momentum=0.9)
# myNet.trainModel()
# myNet.avgTrain(100, plot=True)

# define neural net to use
class BotNeuralNet:
    network = [Layer(64, ACTIV.kBipolar), Layer(64, ACTIV.kBipolar)]
    n : float = 0.001 # learning rate
    m : float = 0.0 # momentum
    e : float = 0.25 # epsilon
    g : float = 0.95 # keep fixed while comparing replay sizes for Q6(c)
    initialization : str = "pretrained" # start from the NN fitted to the Part 2 LUT
    experiment : str = "replay" # "replay" for Q6(c), "gamma" for the completed Q6(b) runs
    replay_n : int = 1 # compare 1, 10, 50; n=1 is the single-update baseline
    replay_backend : str = "numpy" # "cupy" uses the GPU; "numpy" runs the same algorithm on CPU
    seed : int = 42 # keep fixed across replay sizes; independent exploration/shuffle RNGs
    training : bool = True # False for a separate greedy evaluation of this model
    maxEpoch : int = 20000 # offline epochs only; set battle rounds in the Robocode GUI

    @property
    def pretrain_path(self) -> str:
        return f"5{''.join(['-'+str(net.neurons) for net in self.network])}-6/n{self.n}/m{self.m}/nn_pretrained.npz"

    @property
    def online_path(self) -> str:
        base = f"5{''.join(['-' + str(net.neurons) for net in self.network])}-6/n{self.n}/m{self.m}/e{self.e}"
        if self.experiment == "replay":
            return (f"{base}/replay/{self.initialization}/seed{self.seed}/gamma{self.g:g}/"
                    f"{self.replay_backend}/replay{self.replay_n}/nn_online.npz")
        if self.initialization == "random":
            return f"{base}/random/seed{self.seed}/gamma{self.g:g}/nn_online.npz"
        # Preserve the location of the completed gamma=0.95 experiment.
        return f"{base}/nn_online.npz" if self.g == 0.95 else f"{base}/gamma{self.g:g}/nn_online.npz"

    def prepare_online(self, project_root=None):
        from gamma_experiment import prepare_checkpoint
        return prepare_checkpoint(self, project_root)

    @property
    def layers(self) -> list[Layer]:
        return self.network

bot_neural_net = BotNeuralNet()

def robocode():
    checkpoint = bot_neural_net.prepare_online()
    print("Mode:", "online Q-learning" if bot_neural_net.training else "greedy evaluation (no learning)")
    print("Checkpoint:", checkpoint)
    rc = RoboCode(path=str(Path(__file__).resolve().parent / "robocode"))
    atexit.register(rc.stop)

    # Start the server and GUI
    rc.start()

    print("Initialization:", bot_neural_net.initialization, "| seed:", bot_neural_net.seed)
    if bot_neural_net.experiment == "replay":
        print("Replay n:", bot_neural_net.replay_n, "| backend:", bot_neural_net.replay_backend)
    print("Reboot CapPeeler in the GUI after changing replay size, initialization or training mode.")
    print("Select Tracker and the same 800 x 600 arena; set 20000 rounds in the GUI.")
    if bot_neural_net.experiment == "replay":
        print("Train, then set training=False and reboot for evaluation; repeat for replay_n=1,10,50.")
    input("Press Enter AFTER the battle finishes to exit...")

    # Close both
    rc.stop()

def offline_training():
    root = Path(r"C:\Users\nkambo\Documents\github\CPEN502_26-27")
    output = root / "training/qlearning-nn-bipolarsigmoid" / bot_neural_net.pretrain_path

    agent = NNAgent(
        arena_size=(800, 600),  # Change to your battle's actual dimensions
        hiddenNodes=bot_neural_net.layers,
        learningRate=bot_neural_net.n,
        momentum=bot_neural_net.m,
        seed=42,
        maxEpoch=bot_neural_net.maxEpoch,
    )

    if output.exists():
        agent.loadWeights(output)
        print("Continuing training from:", output)
        # agent.network.learningRate = 0.0005
    else:
        print("No saved checkpoint found; starting with new random weights.")

    # Load the table as training examples, not as network weights.
    agent.network.loadTrainingSet(
        root / "training/qlearning/cappeeler.npz",
        arena_size=agent.arena_size,
        energy_scale=agent.energy_scale,
        min_updates=5,
    )

    print("Training states:", len(agent.network.trainingSet["LUT"]))

    history_path = output.with_name(output.stem + "_training.csv")
    previous_errors = []
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as stream:
            previous_errors = [float(row["half_total_squared_error"])
                               for row in csv.DictReader(stream)]
    autosave_interval = 1000

    def autosave(epoch, errors):
        if epoch % autosave_interval == 0:
            agent.saveWeights(output)
            # Full history makes retries/final saving safe without duplicate rows.
            agent.network.plotTrainingHistory(
                output, previous_errors + list(errors), append=False, show=False)

    print(f"Autosaving weights, CSV and plot every {autosave_interval} epochs.")

    success, errors = agent.network.trainModel(
        sequentialUpdates=False,
        plot=False,
        progress_interval=100,
        stop_on_interrupt=True,  # Ctrl+C stops training and proceeds to saving.
        epoch_callback=autosave,
    )

    print("Reached error threshold:", success)
    print("Epochs:", len(errors))
    if errors:
        print("Final total squared error / 2:", errors[-1])
    else:
        print("Stopped before the first epoch completed; saving current weights.")

    # Save a separate checkpoint for the pretrained NN agent.
    agent.saveWeights(output)
    print("Saved:", output)

    # Save the curve and raw epoch errors beside the checkpoint, then display it.
    if errors:
        plot_path = agent.network.plotTrainingHistory(
            output, previous_errors + errors, append=False, show=True)
        print("Training plot:", plot_path)

if __name__ == "__main__":
    # offline_training()
    robocode()
