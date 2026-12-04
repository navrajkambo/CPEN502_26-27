"""Place in <project>/test and run: python test/plot_nn_comparisons.py.

Requires matplotlib and numpy. Reads CSVs only; never changes training data.
"""
from __future__ import annotations

import argparse
import csv
import re
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _metadata(path, root):
    parts = path.relative_to(root).parts[:-1]
    architecture = next((p for p in parts if re.fullmatch(r"\d+(?:-\d+)+", p)), None)
    if architecture is None:
        raise ValueError("No architecture folder such as 5-64-64-6")
    def parameter(prefix):
        value = next((p[1:] for p in parts if re.fullmatch(prefix + r"[0-9.eE+\-]+", p)), None)
        return float(value) if value is not None else None
    return architecture, parameter("n"), parameter("m")


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("CSV has no data rows")
    return rows


def _label(run):
    return f"η={run['lr']:g}, m={run['momentum']:g}" if run['lr'] is not None and run['momentum'] is not None else str(run['relative'].parent)


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _rolling(values, window):
    # Full windows only: the first plotted point represents `window` rounds.
    values = np.asarray(values, dtype=float)
    cumulative = np.r_[0.0, np.cumsum(values)]
    return (cumulative[window:] - cumulative[:-window]) / window


def plot_nn_comparisons(training_root=None, output_dir=None, window=50,
                        error_threshold=0.05):
    """Plot each architecture's offline runs and all frozen-policy evaluations.

    Default layout: <project>/test/this_file.py and
    <project>/training/qlearning-nn-bipolarsigmoid/<architecture>/n<lr>/m<m>/.
    Returns the output directory. Pass explicit paths for another layout.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    project = Path(__file__).resolve().parent.parent
    root = (Path(training_root) if training_root is not None else
            project / "training" / "qlearning-nn-bipolarsigmoid").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Training folder does not exist: {root}")
    output = Path(output_dir).resolve() if output_dir is not None else root / "comparisons"
    output.mkdir(parents=True, exist_ok=True)
    training = defaultdict(list)
    evaluations = []
    for path in sorted(root.rglob("*.csv")):
        is_training = path.name.endswith("_training.csv")
        is_evaluation = path.name.endswith("_evaluation.csv")
        if not (is_training or is_evaluation):
            continue
        try:
            architecture, lr, momentum = _metadata(path, root)
            rows = _read(path)
            run = dict(architecture=architecture, lr=lr, momentum=momentum,
                       relative=path.relative_to(root))
            if is_training:
                epoch = np.array([float(r['epoch']) for r in rows])
                error = np.array([float(r['half_total_squared_error']) for r in rows])
                if not np.all(np.isfinite(epoch)) or not np.all(np.isfinite(error)):
                    raise ValueError("Non-finite epoch/error")
                if np.any(np.diff(epoch) <= 0):
                    raise ValueError("Epochs must increase; check appended/restarted histories")
                if np.any(error < 0):
                    raise ValueError("Negative squared error")
                if np.any(error == 0):
                    warnings.warn(f"{path}: zero errors omitted from logarithmic plot")
                run.update(epoch=epoch, error=error)
                training[architecture].append(run)
            else:
                # File naming identifies evaluation; epsilon alone cannot prove learning was disabled.
                if any(float(r.get('epsilon') or 0) != 0 for r in rows):
                    raise ValueError("Evaluation contains nonzero epsilon; excluded from greedy comparison")
                outcomes = [r['outcome'].strip().lower() for r in rows]
                if any(x not in {'win', 'loss', 'draw'} for x in outcomes):
                    raise ValueError("Expected outcomes win/loss/draw")
                rewards = np.array([float(r['reward']) for r in rows])
                if not np.all(np.isfinite(rewards)):
                    raise ValueError("Non-finite reward")
                run.update(wins=np.array([x == 'win' for x in outcomes]),
                           outcomes=outcomes, rewards=rewards)
                evaluations.append(run)
        except (ValueError, KeyError, OSError) as exc:
            warnings.warn(f"Skipping {path}: {exc}")

    summaries = []
    for architecture, runs in sorted(training.items()):
        fig, ax = plt.subplots(figsize=(11, 6))
        for run in runs:
            positive = run['error'] > 0
            ax.plot(run['epoch'][positive], run['error'][positive], label=_label(run), linewidth=1.2)
            crossing = np.flatnonzero(run['error'] <= error_threshold) if error_threshold is not None else []
            summaries.append(dict(architecture=architecture, learning_rate=run['lr'],
                momentum=run['momentum'], final_epoch=run['epoch'][-1],
                final_half_total_squared_error=run['error'][-1],
                first_epoch_at_threshold=run['epoch'][crossing[0]] if len(crossing) else '',
                source=str(run['relative'])))
        if error_threshold is not None and error_threshold > 0:
            ax.axhline(error_threshold, color='black', linestyle='--', linewidth=1,
                       label=f"Stopping threshold = {error_threshold:g}")
        ax.set(yscale='log', xlabel='Epoch (including resumed training)',
               ylabel='Half total squared error', title=f'Offline LUT training — {architecture}')
        ax.grid(True, which='both', alpha=.2)
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
        _save(fig, output, f'training_{architecture}')

    evaluation_summary = []
    if evaluations:
        # Include hyperparameters to distinguish several evaluated models of one architecture.
        labels = [f"{r['architecture']} | {_label(r)}" for r in evaluations]
        if len(set(labels)) != len(labels):
            labels = [f"{label} | {r['relative'].stem}" for label, r in zip(labels, evaluations)]
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        colours = plt.get_cmap('tab20')
        for index, (run, label) in enumerate(zip(evaluations, labels)):
            n = len(run['wins'])
            if n >= window:
                x = np.arange(window, n + 1)
                axes[0].plot(x, 100 * _rolling(run['wins'], window), label=label, color=colours(index % 20))
                axes[1].plot(x, _rolling(run['rewards'], window), color=colours(index % 20))
            else:
                warnings.warn(f"{label}: fewer than {window} rounds; included in summary only")
            evaluation_summary.append(dict(architecture=run['architecture'], learning_rate=run['lr'],
                momentum=run['momentum'], rounds=n, wins=int(run['wins'].sum()),
                losses=run['outcomes'].count('loss'), draws=run['outcomes'].count('draw'),
                win_rate_percent=100 * run['wins'].mean(), average_reward=run['rewards'].mean(),
                source=str(run['relative'])))
        axes[0].set(ylabel=f'Win rate, last {window} rounds (%)', ylim=(0, 100), title='Greedy evaluation comparison (ε = 0)')
        axes[1].set(xlabel='Evaluation round within each CSV', ylabel=f'Mean reward, last {window} rounds')
        for ax in axes:
            ax.grid(alpha=.25)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, legend_labels, fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
        _save(fig, output, 'evaluation_curves')
        fig, axes = plt.subplots(2, 1, figsize=(12, 9))
        x = np.arange(len(labels))
        for ax, key, title in zip(axes, ['win_rate_percent', 'average_reward'], ['Overall win rate (%)', 'Overall mean reward']):
            bars = ax.bar(x, [r[key] for r in evaluation_summary], color=[colours(i % 20) for i in x])
            ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
            ax.set_ylabel(title)
            ax.set_xticks(x, labels, rotation=25, ha='right', fontsize=8)
            ax.grid(axis='y', alpha=.2)
            ax.margins(y=.15)
        axes[0].set_title('Saved-model evaluation summary')
        fig.tight_layout()
        _save(fig, output, 'evaluation_summary')

    for name, rows in [('training_summary', summaries), ('evaluation_summary', evaluation_summary)]:
        if rows:
            with (output / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    if not summaries and not evaluation_summary:
        raise ValueError('No usable training or evaluation CSVs found; see warnings above')
    print(f'Compared {len(summaries)} training runs and {len(evaluation_summary)} evaluations.\nSaved plots and summaries to: {output}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--window', type=int, default=50)
    parser.add_argument('--threshold', type=float, default=.05)
    args = parser.parse_args()
    plot_nn_comparisons(args.training_root, args.output_dir, args.window, args.threshold)
