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


def robocode():
    rc = RoboCode(path="robocode")
    atexit.register(rc.stop)

    # Start the server and GUI
    rc.start()

    # Do something with RoboCode
    time.sleep(30)

    input("Press any key to exit...")

    # Close both
    rc.stop()

def offline_training():
    root = Path(r"C:\Users\nkambo\Documents\Github\CPEN502_26-27")
    output = root / "training/qlearning-nn-bipolarsigmoid/5-64-64-32-6/n0.0005/m0.0/nn_pretrained.npz"
    layers = [Layer(64, ACTIV.kBipolar), Layer(64, ACTIV.kBipolar), Layer(32, ACTIV.kBipolar)]

    agent = NNAgent(
        arena_size=(800, 600),  # Change to your battle's actual dimensions
        hiddenNodes=layers,
        learningRate=0.0005,
        momentum=0.0,
        seed=42,
        maxEpoch=200000,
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

# offline_training()
robocode()