"""Inspect saved policies without changing their weights or running battles.

Grid action shares describe hypothetical equally weighted observations, not
measured battle frequencies. Replay actions are actual stored selections, but
do not prove that a movement or bullet was physically produced.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from NNAgent import NNAgent
from NNInterface import Layer
from BaseInterface import ACTIV
from LUTInterface import Action, LUTInterface, State


def main():
    base = ROOT / 'training/qlearning-nn-bipolarsigmoid/5-64-64-6/n0.001/m0.0'
    paths = {
        'Part 2 LUT': ROOT / 'training/qlearning/cappeeler.npz',
        'Offline pretrained': base / 'nn_pretrained.npz',
        'Online baseline': base / 'e0.25/nn_online.npz',
        'Replay n=10': base / 'e0.25/replay/pretrained/seed42/gamma0.95/numpy/replay10/nn_online.npz',
        'Replay n=50': base / 'e0.25/replay/pretrained/seed42/gamma0.95/numpy/replay50/nn_online.npz',
    }
    grids = {
        'LUT representatives': list(itertools.product([75, 275, 700], [0, -90, 180, 90], [15, 50, 85], [15, 50, 85])),
        'Continuous grid': list(itertools.product([50, 100, 150, 275, 400, 550, 700, 850, 1000], range(-180, 180, 30), [10, 30, 50, 85, 100], [10, 30, 50, 85, 100])),
        'Start energy': list(itertools.product([100, 275, 500, 700, 900], range(-180, 180, 30), [100], [100])),
    }
    output = ROOT / 'doc/Part 3/action_audit'
    output.mkdir(parents=True, exist_ok=True)
    report = {'method': __doc__, 'models': {}}
    rows = []
    for label, path in paths.items():
        is_lut = label == 'Part 2 LUT'
        agent = LUTInterface() if is_lut else NNAgent(hiddenNodes=[Layer(64, ACTIV.kBipolar), Layer(64, ACTIV.kBipolar)])
        agent.loadWeights(path)
        original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = {'source': str(path.relative_to(ROOT)), 'sha256': original_hash, 'grids': {}}
        def values(state):
            return agent.Q[state.to_tuple()] if is_lut else agent.predict(state)
        for name, observations in grids.items():
            counts = np.zeros(len(Action))
            for obs in observations:
                q = values(State(*obs))
                best = np.flatnonzero(q == q.max())
                counts[best] += 1 / len(best)
            shares = {a.name: float(100 * counts[int(a)] / len(observations)) for a in Action}
            entry['grids'][name] = {'states': len(observations), 'greedy_share_percent': shares}
            rows.append({'model': label, 'grid': name, 'states': len(observations), **shares})
        if is_lut:
            counts = agent.update_counts.sum(axis=(0, 1, 2, 3))
            entry['historical_update_counts'] = {a.name: int(counts[int(a)]) for a in Action}
        else:
            with np.load(path, allow_pickle=False) as data:
                if 'replay_actions' in data:
                    actions = data['replay_actions']
                    entry['stored_replay_selections'] = {a.name: int(np.sum(actions == int(a))) for a in Action}
                    entry['stored_replay_examples'] = []
                    indices = sorted(set([0, len(actions) // 2, len(actions) - 1])) if len(actions) else []
                    for i in indices:
                        state = data['replay_states'][i]
                        q = values(State(*state))
                        entry['stored_replay_examples'].append({
                            'state': state.tolist(), 'stored_action': Action(int(actions[i])).name,
                            'current_q': {a.name: float(q[int(a)]) for a in Action},
                            'terminal': bool(data['replay_done'][i]),
                        })
        entry['common_examples'] = []
        for obs in [(275, 0, 85, 85), (500, 0, 100, 100), (139, 0, 84, 103)]:
            q = values(State(*obs))
            entry['common_examples'].append({'state': obs, 'q': {a.name: float(q[int(a)]) for a in Action},
                                             'best': [Action(int(i)).name for i in np.flatnonzero(q == q.max())]})
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hash
        report['models'][label] = entry
        print(label, json.dumps(entry['grids']))
        if 'stored_replay_selections' in entry: print('Stored selections:', entry['stored_replay_selections'])
        if is_lut: print('Historical LUT updates:', entry['historical_update_counts'])
    (output / 'policy_action_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'policy_action_shares.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', output)


if __name__ == '__main__':
    main()
