"""Plot saved Q6(c) runs selected by the configuration in src/main.py."""
import argparse
import copy
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from main import bot_neural_net


def plot_replay_comparison(window=200):
    if window < 1:raise ValueError('window must be positive')
    config=copy.copy(bot_neural_net);config.experiment='replay'
    output=(ROOT/'doc/Part 3/comparisons/replay'/config.initialization/
            f'seed{config.seed}'/f'gamma{config.g:g}'/config.replay_backend)
    summary=[]
    for phase in ('training','evaluation'):
        fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
        found=False
        for n in (1,10,50):
            config.replay_n=n
            # Keep the original baseline's training and evaluation paired.
            selected=copy.copy(config)
            if n == 1:
                selected.experiment='gamma'
            p=ROOT/'training/qlearning-nn-bipolarsigmoid'/selected.online_path
            p=p.with_suffix('.csv') if phase=='training' else p.with_name('nn_online_evaluation.csv')
            if not p.exists():continue
            with p.open(newline='',encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
            if not r:continue
            wins=np.array([x['outcome']=='win' for x in r],dtype=float)
            rewards=np.array([float(x['reward']) for x in r])
            summary.append(dict(phase=phase,n=n,rounds=len(r),win_rate_percent=100*wins.mean(),
                                mean_reward=rewards.mean(),source=str(p.relative_to(ROOT))))
            found=True
            if len(r)>=window:
                x=np.arange(window,len(r)+1)
                for ax,values in zip(axes,(100*wins,rewards)):
                    c=np.r_[0.,np.cumsum(values)]
                    ax.plot(x,(c[window:]-c[:-window])/window,label=f'n={n}' + (' (original baseline)' if n == 1 else ''))
        if not found:
            plt.close(fig);continue
        output.mkdir(parents=True,exist_ok=True)
        axes[0].set(title=f'Replay {phase} against Tracker — γ={config.g:g}, seed={config.seed}, {config.replay_backend}',
                    ylabel=f'Win rate, last {window} rounds (%)',ylim=(0,100))
        axes[1].set(ylabel=f'Mean reward, last {window} rounds',xlabel=f'Recorded {phase} round')
        for ax in axes:
            ax.grid(alpha=.25)
            if ax.get_legend_handles_labels()[0]:ax.legend(loc='lower right')
        fig.tight_layout()
        for extension in ('png','pdf'):fig.savefig(output/f'replay_{phase}.{extension}',dpi=220)
        plt.close(fig)
    if summary:
        with (output/'replay_summary.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
        print('Saved comparison:',output)
    else:print('No saved replay CSVs yet. Run the battles first.')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',type=int,default=200)
    args=parser.parse_args();plot_replay_comparison(args.window)
