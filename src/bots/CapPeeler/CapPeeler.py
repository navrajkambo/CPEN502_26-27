"""CapPeeler: five-tick actions trained with a LUT or a neural TD agent."""
import csv
import os
from pathlib import Path
import sys
import subprocess
import traceback

# robocode launches this file from the bot directory.
SOURCE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE_DIR))

from LUTInterface import LUTInterface, Action, State, EpsilonSchedule
from NNAgent import NNAgent
from NNInterface import Layer
from BaseInterface import ACTIV
from BotDiagnostics import BotDiagnostics
from robocode_tank_royale.bot_api import Color
from robocode_tank_royale.bot_api.bot import Bot
# from robocode_tank_royale.bot_api.bot_info import BotInfo
from robocode_tank_royale.bot_api.events import (
    BotDeathEvent,
    BulletHitBotEvent,
    DeathEvent,
    GameEndedEvent,
    HitBotEvent,
    HitByBulletEvent,
    HitWallEvent,
    RoundEndedEvent,
    RoundStartedEvent,
    ScannedBotEvent,
    TickEvent,
    WonRoundEvent,
)

# https://robocode.dev/api/python/api/bot_api.html (events from here)

class CapPeeler(Bot):
    ACTION_TICKS = 5
    TARGET_TIMEOUT = 30

    def __init__(self, epsilon_start: float = 0.8,
                 epsilon_zero_at_battle: int | None = None,
                 epsilon_decay: EpsilonSchedule.Decay = EpsilonSchedule.Decay.kLinear,
                 algorithm: LUTInterface.Algorithm = LUTInterface.Algorithm.kQLearning,
                 reward_mode: LUTInterface.RewardMode = LUTInterface.RewardMode.kIntermediate,
                 training: bool = True,
                 table_path: str | Path | None = None,
                 seed: int | None = None,
                 diagnostics_enabled: bool = True,
                 epsilon_perf_interval: int = 200,
                 epsilon_perf_rounds: int = 10,
                 backend: str = "lut",
                 nn_learning_rate: float = 0.01,
                 nn_momentum: float = 0.0,
                 nn_hidden_nodes: list[Layer] | None = None,
                 nn_replay_size: int = 1,
                 nn_replay_backend: str = "numpy"):
        super().__init__()

        self.training = training
        if backend not in ("lut", "nn"):
            raise ValueError("backend must be 'lut' or 'nn'")
        self.backend = backend
        checkpoint_name = "cappeeler_nn.npz" if backend == "nn" else "cappeeler.npz"
        self.table_path = Path(table_path) if table_path is not None else SOURCE_DIR.parent / "training" / checkpoint_name
        self.algorithm = algorithm
        self.reward_mode = reward_mode
        self.metrics_path = (self.table_path.with_suffix(".csv") if training else self.table_path.with_name(self.table_path.stem + "_evaluation.csv"))
        self._evaluation_episodes = 0
        if not training and self.metrics_path.exists():
            with self.metrics_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    self._evaluation_episodes = max(self._evaluation_episodes, int(row["episode"]))
        # Keep the existing attribute name so the battle callbacks work with
        # either implementation of choose_action/update/save/load.
        self.qtable = (NNAgent(epsilon=epsilon_start, seed=seed,
                               learningRate=nn_learning_rate, momentum=nn_momentum,
                               hiddenNodes=nn_hidden_nodes, replay_size=nn_replay_size,
                               replay_backend=nn_replay_backend)
                       if backend == "nn" else LUTInterface(epsilon=epsilon_start, seed=seed))

        # Settings come directly from the parameters supplied in main().
        if not isinstance(self.algorithm, LUTInterface.Algorithm):
            raise ValueError("algorithm must be a LUTInterface.Algorithm")

        if not isinstance(self.reward_mode, LUTInterface.RewardMode):
            raise ValueError("reward_mode must be a LUTInterface.RewardMode")

        if self.table_path.exists():
            self.qtable.loadWeights(self.table_path)
        elif not self.training:
            raise FileNotFoundError(f"Train an agent before evaluation: {self.table_path}")
        elif backend == "lut" and self.training and not self.table_path.exists() and epsilon_start == 0:
            self.qtable.initialize_random() # randomly initialize weights when epsilon is 0

        if epsilon_zero_at_battle is not None:
            self.qtable.configure_epsilon(
                start=epsilon_start,
                zero_at_battle=epsilon_zero_at_battle,
                mode=epsilon_decay,
                perf_interval=epsilon_perf_interval,
                perf_rounds=epsilon_perf_rounds,
            )
        elif (epsilon_decay == EpsilonSchedule.Decay.kLinearPerf
              and (self.qtable.epsilon_schedule is None
                   or self.qtable.epsilon_schedule.mode != EpsilonSchedule.Decay.kLinearPerf)):
            raise ValueError("kLinearPerf requires epsilon_zero_at_battle or a saved kLinearPerf schedule")

        self.set_event_priority(TickEvent, 0) # process scans, damage and death before each learning decision.
        self._reset_episode()
        # Compile optional CUDA kernels before bot.start() joins a battle.
        if backend == "nn" and training:
            self.qtable.warmup_replay()
        self.diagnostics = None
        if diagnostics_enabled: # NK - tried to diagnose ui freezing issue
            self.diagnostics = BotDiagnostics(self.table_path.with_suffix(".diagnostics.log"))

    def _reset_episode(self) -> None: # reset state action reward and target between rounds
        self._target = None
        self._state: State | None = None
        self._action = None
        self._action_turn = 0
        self._reward = 0.0
        self._total_reward = 0.0
        self._steps = 0
        self._outcome = None
        self._finished = False
        self._round_end = None

    def on_round_started(self, e: RoundStartedEvent) -> None:
        self._heartbeat(f"starting round {e.round_number}")
        self._finish_episode()
        self._reset_episode()
        if isinstance(self.qtable, NNAgent):
            # Dimensions become available after the game starts.
            self.qtable.set_arena_size((self.arena_width, self.arena_height))

    def _heartbeat(self, phase) -> None: # CHATGPT
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.heartbeat(phase)

    def run(self) -> None:
        self.body_color = Color.from_rgb(255, 0, 255) # purple
        self.turret_color = Color.from_rgb(255, 255, 255)
        self.adjust_gun_for_body_turn = True
        self.adjust_radar_for_body_turn = True
        self.adjust_radar_for_gun_turn = True
        while self.running:
            self.go() # this is a baseclass inherited method, dispatches callbacks (nonblocking commands only)

    def on_scanned_bot(self, e: ScannedBotEvent) -> None:
        if self._outcome is not None or self._finished or self._round_end is not None:
            return
        if (self._target is None or e.scanned_bot_id == self._target[0] or e.turn_number - self._target[4] > self.TARGET_TIMEOUT):
            self._target = (e.scanned_bot_id, e.x, e.y, e.energy, e.turn_number)

    def _observation(self) -> State:
        _, x, y, energy, _ = self._target
        return State(distance=self.distance_to(x, y), bearing=self.bearing_to(x, y), own_energy=self.energy, enemy_energy=energy)

    def on_tick(self, e: TickEvent) -> None:
        if self._outcome is not None or self._finished or self._round_end is not None:
            return
        self._heartbeat(f"tick {e.turn_number}") # diagnostic
        self.radar_turn_rate = 45 # radar's rotation speed in degrees per turn (positive for clockwise, negative for counter-clockwise)
        if self._target is None:
            self.target_speed = 0
            self.turn_rate = 0
            self.set_fire(0)
            return
        state = self._observation() # current state, while self._state is the previous state
        if self._state is None or e.turn_number - self._action_turn >= self.ACTION_TICKS:
            # SARSA must bootstrap from the action actually executed next.
            sarsa = self.algorithm is LUTInterface.Algorithm.kSarsa
            next_action = self.qtable.choose_action(state, explore=self.training) if sarsa else None
            if self._state is not None:
                if self.training:
                    self.qtable.update(self._state, self._action, self._reward, state,
                                       next_action=next_action)
            self._reward = 0.0
            self._state = state
            self._action = next_action if sarsa else self.qtable.choose_action(state, explore=self.training)
            self._action_turn = e.turn_number
            self._steps += 1
        self._execute_action(e.turn_number)

    def _execute_action(self, turn):
        # reset previous commands
        self.target_speed = 0
        self.turn_rate = 0
        self.set_fire(0)
        _, x, y, _, seen = self._target
        fresh = turn - seen <= self.TARGET_TIMEOUT # was enemy position recorded within the last 30 ticks
        self.gun_turn_rate = self.gun_bearing_to(x, y) if fresh else 0 #turn the gun toward the opponent’s last known position or stop rotation
        action = Action(self._action)
        if action == Action.FORWARD:
            self.target_speed = 8
        elif action == Action.BACKWARD:
            self.target_speed = -8
        elif action == Action.LEFT:
            self.turn_rate = 10
        elif action == Action.RIGHT:
            self.turn_rate = -10
        elif action == Action.FACE_ENEMY and fresh:
            self.turn_rate = self.bearing_to(x, y) # turns the tank toward the enemy.
        elif action == Action.FIRE and fresh:
            if abs(self.gun_bearing_to(x, y)) <= 10 and self.energy > 3: # check if the gun points within 10 deg of the enemy’s last known position and energy is greater than 3 (enough to cover the shot energy cost)
                self.set_fire(3)

    def _add_reward(self, reward: int, terminal: bool = False):
        if getattr(self, "reward_mode", LUTInterface.RewardMode.kIntermediate) == LUTInterface.RewardMode.kTerminal and not terminal:
            return
        if not self._finished:
            self._total_reward += reward
            if self._state is not None:
                self._reward += reward

    def on_bullet_hit(self, e: BulletHitBotEvent) -> None:
        self._add_reward(10)

    def on_hit_by_bullet(self, e: HitByBulletEvent) -> None:
        self._add_reward(-10)

    def on_hit_wall(self, e: HitWallEvent) -> None:
        self._add_reward(-5)

    def on_hit_bot(self, e: HitBotEvent) -> None:
        self._add_reward(-3)

    def on_bot_death(self, e: BotDeathEvent) -> None:
        if self._target is not None and e.victim_id == self._target[0]:
            # Keep the last observation for the pending transition; allow retargeting.
            self._target = (self._target[0], *self._target[1:4], -self.TARGET_TIMEOUT - 1)

    def on_death(self, e: DeathEvent) -> None:
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None: # CHATGPT
            # Continue monitoring: a stall can happen while waiting for the next
            # round or saving the preceding one, even after the bot has died.
            diagnostics.heartbeat(f"died on turn {e.turn_number}; waiting for round end")
            diagnostics.record(f"died on turn {e.turn_number}; waiting for round end")
        if self._outcome is None:
            self._outcome = "loss"
            self._add_reward(-100, terminal=True)

    def on_won_round(self, e: WonRoundEvent) -> None:
        if self._outcome is None:
            self._outcome = "win"
            self._add_reward(100, terminal=True)

    def on_round_ended(self, e: RoundEndedEvent) -> None:
        self._heartbeat(f"round {e.round_number} ended; waiting for next round or game end")
        self._round_end = e # API 1.4.0 flushes final events AFTER this callback returns. # (ChatGPT)

    def on_game_ended(self, e: GameEndedEvent) -> None:
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.idle(f"game ended after {e.number_of_rounds} rounds")
        self._finish_episode()
        self._plot_performance()

    def _plot_performance(self): # CHATGPT
        completed = self.qtable.episodes if self.training else self._evaluation_episodes
        if (not self.metrics_path.exists()
                or getattr(self, "_plotted_episode", None) == completed):
            return
        # A separate process keeps the plotting GUI on its own main thread and
        # leaves the bot free to receive future game/server events.
        # Do not inherit the booter's pipes: a plot window can outlive the bot.
        # Keep errors in a file instead of sending them to the battle console.
        try:
            with self.metrics_path.with_suffix(".plot.log").open("a") as plot_log:
                subprocess.Popen(
                    [sys.executable, str(SOURCE_DIR / "plot_learning.py"),
                     str(self.metrics_path.resolve()), "--show"],
                    stdin=subprocess.DEVNULL, stdout=plot_log, stderr=subprocess.STDOUT,
                    close_fds=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
        except OSError as error:
            diagnostics = getattr(self, "diagnostics", None)
            if diagnostics is not None:
                diagnostics.record(f"Could not launch plot: {error}")
            return
        self._plotted_episode = completed

    def on_game_aborted(self, e: None) -> None:
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.idle("game aborted")
        # Tank Royale supplies None for this callback, rather than an event object.
        self._finish_episode()

    def _finish_episode(self):
        e: RoundEndedEvent | None = self._round_end
        if e is None or self._finished:
            return
        # after all terminal-turn rewards have been collected.
        if self.training and self._state is not None:
            self.qtable.update(self._state, self._action, self._reward, done=True)
        self._finished = True
        if self.training:
            self.qtable.episodes += 1
            self.qtable.decay_epsilon()
            try:
                self.qtable.saveWeights(self.table_path) # save table
            except OSError: # CHATGPT
                diagnostics = getattr(self, "diagnostics", None)
                if diagnostics is not None:
                    diagnostics.record(f"Checkpoint save failed at episode {self.qtable.episodes}:\n" + traceback.format_exc())
                raise
            episode = self.qtable.episodes
        else:
            # Evaluation progress is independent of the saved training count.
            self._evaluation_episodes += 1
            episode = self._evaluation_episodes
        effective_epsilon = self.qtable.epsilon if self.training else 0.0
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        header = not self.metrics_path.exists() or self.metrics_path.stat().st_size == 0
        with self.metrics_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if header:
                writer.writerow(("episode", "round", "outcome", "reward",
                                 "turns", "actions", "epsilon"))
            writer.writerow((episode, e.round_number,
                             self._outcome or "draw", self._total_reward,
                             e.turn_number, self._steps, effective_epsilon))
        print(f"Round {e.round_number}: {self._outcome or 'draw'}, "
              f"reward={self._total_reward:g}, epsilon={effective_epsilon:.3f}")


def main():
    from main import bot_neural_net

    checkpoint = bot_neural_net.prepare_online()
    bot = CapPeeler(
        backend="nn",  # 'lut' for the Part 2 agent
        nn_hidden_nodes=bot_neural_net.layers,
        nn_learning_rate=bot_neural_net.n,
        nn_momentum=bot_neural_net.m,
        nn_replay_size=bot_neural_net.replay_n if bot_neural_net.experiment == "replay" else 1,
        nn_replay_backend=bot_neural_net.replay_backend if bot_neural_net.experiment == "replay" else "numpy",
        epsilon_start=bot_neural_net.e,
        epsilon_zero_at_battle=None, # preserve the prepared/saved exploration schedule
        epsilon_decay=EpsilonSchedule.Decay.kLinearPerf,  # or EpsilonSchedule.Decay.kStep
        epsilon_perf_interval=200,
        epsilon_perf_rounds=10,
        algorithm=LUTInterface.Algorithm.kQLearning,  # or LUTInterface.Algorithm.kSarsa
        reward_mode=LUTInterface.RewardMode.kIntermediate,  # or LUTInterface.RewardMode.kTerminal
        training=bot_neural_net.training,
        table_path=checkpoint, # includes the selected gamma, already set in the checkpoint
        seed=None, # Set an integer for repeatable initialization and exploration.
        diagnostics_enabled=True, # ChatGPT (in an attempt to diagnose freezing UI)
    )
    try:
        bot.start()
    finally:
        if bot.diagnostics is not None:
            bot.diagnostics.close()


if __name__ == "__main__":
    main()
