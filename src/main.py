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
    g : float = 0.95 # gamma
    maxEpoch : int = 40000

    @property
    def pretrain_path(self) -> str:
        return f"5{''.join(['-'+str(net.neurons) for net in self.network])}-6/n{self.n}/m{self.m}/nn_pretrained.npz"

    @property
    def online_path(self) -> str:
        return f"5{''.join(['-' + str(net.neurons) for net in self.network])}-6/n{self.n}/m{self.m}/e{self.e}/nn_online.npz"

    @property
    def layers(self) -> list[Layer]:
        return self.network

bot_neural_net = BotNeuralNet()

def robocode():
    rc = RoboCode(path=str(Path(__file__).resolve().parent / "robocode"))
    atexit.register(rc.stop)

    # Start the server and GUI
    rc.start()

    # Do something with RoboCode
    time.sleep(30)

    input("Press any key to exit...")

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
