"""Compare sequential NumPy/CuPy replay latency before running a battle."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from NNAgent import NNAgent
from NNInterface import Layer
from BaseInterface import ACTIV
from LUTInterface import State


def benchmark(steps=30):
    results=[]
    for backend in ('numpy','cupy'):
        for n in (1,10,50):
            agent=NNAgent(hiddenNodes=[Layer(64,ACTIV.kBipolar),Layer(64,ACTIV.kBipolar)],
                          seed=42,learningRate=.001,replay_size=n,replay_backend=backend)
            agent.warmup_replay()
            for i in range(n):agent.update(State(200+i,0,90,80),i%6,1,State(210+i,5,89,79))
            times=[]
            for i in range(steps):
                t=time.perf_counter()
                agent.update(State(220,0,85,75),i%6,1,State(225,5,84,74))
                times.append(1000*(time.perf_counter()-t))
            result=dict(backend=backend,n=n,steps=steps,mean_ms=float(np.mean(times)),
                        p95_ms=float(np.percentile(times,95)))
            results.append(result);print(result,flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    results=benchmark(args.steps)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
