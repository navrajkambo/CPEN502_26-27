import copy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from NNAgent import NNAgent
from NNInterface import Layer
from BaseInterface import ACTIV
from LUTInterface import State
from main import BotNeuralNet


class ReplayTests(unittest.TestCase):
    state = State(250, -20, 85, 60)
    following = State(300, 30, 80, 50)

    def agent(self, n=1, backend='numpy', activation=ACTIV.kBipolar):
        return NNAgent(hiddenNodes=[Layer(4, activation), Layer(3, activation)],
                       learningRate=.0001, momentum=.3, seed=42,
                       replay_size=n, replay_backend=backend)

    def test_warmup_capacity_eviction_and_no_extra_update(self):
        agent=self.agent(3)
        for step in range(6):
            with patch.object(agent, '_learn_transition', wraps=agent._learn_transition) as learn:
                agent.update(self.state, step % 6, step, self.following)
                self.assertEqual(learn.call_count,min(step+1,3))
                self.assertEqual(agent.last_replay_updates,min(step+1,3))
        self.assertEqual([t[2] for t in agent.replay_buffer],[3.,4.,5.])

    def test_recomputed_targets_match_manual_sequential_steps(self):
        agent=self.agent(3)
        agent.update(self.state,0,2,self.following)
        before=copy.deepcopy(agent)
        newest=(self.following,4,3.,None,True,None)
        transitions=list(before.replay_buffer)+[newest]
        order=before.replay_rng.permutation(2)
        expected_error=None
        for i in order:
            error=before._learn_transition(*transitions[i])
            if i==1:expected_error=error
        actual=agent.update(self.following,4,3,done=True)
        self.assertEqual(actual,expected_error)
        for x,y in zip(agent.network.weights,before.network.weights):
            np.testing.assert_array_equal(x,y)

    def test_resume_restores_buffer_shuffle_and_momentum(self):
        agent=self.agent(3)
        agent.update(self.state,0,2,self.following)
        agent.update(self.following,4,-5,done=True)
        with TemporaryDirectory() as directory:
            path=Path(directory)/'agent.npz';agent.saveWeights(path)
            restored=self.agent();restored.loadWeights(path)
            self.assertEqual(restored.replay_size,3)
            self.assertEqual(list(restored.replay_buffer),list(agent.replay_buffer))
            self.assertEqual(agent.update(self.state,2,3,self.following),
                             restored.update(self.state,2,3,self.following))
            for x,y in zip(agent.network.weights,restored.network.weights):np.testing.assert_array_equal(x,y)

    def test_old_checkpoint_loads_without_replay_fields(self):
        agent=self.agent()
        with TemporaryDirectory() as directory:
            p=Path(directory)/'old.npz';agent.saveWeights(p)
            with np.load(p,allow_pickle=False) as data:
                payload={k:data[k] for k in data.files if not k.startswith('replay_')}
            meta=json.loads(str(payload['metadata'].item()))
            for k in ['replay_size','replay_rng','replay_backend']:meta.pop(k)
            payload['metadata']=json.dumps(meta);np.savez(p,**payload)
            restored=self.agent(10);restored.loadWeights(p)
            self.assertEqual(restored.replay_size,1)
            self.assertEqual(len(restored.replay_buffer),0)

    def test_invalid_replay_does_not_replace_live_weights(self):
        agent=self.agent(3);agent.update(self.state,0,2,self.following)
        before=[w.copy() for w in agent.network.weights]
        with TemporaryDirectory() as directory:
            p=Path(directory)/'bad.npz';agent.saveWeights(p)
            with np.load(p,allow_pickle=False) as data:payload={k:data[k] for k in data.files}
            payload['replay_actions']=np.array([6]);np.savez(p,**payload)
            with self.assertRaises(ValueError):agent.loadWeights(p)
        for x,y in zip(before,agent.network.weights):np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):agent.update(self.state,0,2,self.following,next_action=1)

    def test_experiments_share_initialization_and_have_separate_paths(self):
        with TemporaryDirectory() as directory:
            config=BotNeuralNet();config.experiment='replay';config.replay_backend='numpy'
            config.training=True;config.initialization='random';config.g=.95
            initial=None;paths=[]
            for n in (1,10,50):
                config.replay_n=n;p=config.prepare_online(directory);paths.append(p)
                with np.load(p,allow_pickle=False) as data:
                    weights=[data[f'weight_{i}'].copy() for i in range(3)]
                    self.assertEqual(json.loads(str(data['metadata'].item()))['replay_size'],n)
                if initial is None:initial=weights
                for a,b in zip(initial,weights):np.testing.assert_array_equal(a,b)
            self.assertEqual(len(set(paths)),3)


class CuPyReplayTests(unittest.TestCase):
    state = ReplayTests.state
    following = ReplayTests.following
    agent = ReplayTests.agent
    def test_gpu_matches_cpu_sequential_replay(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest('Optional CuPy dependency is not installed')
        self.assertGreater(cp.cuda.runtime.getDeviceCount(),0)
        for activation in (ACTIV.kBinary,ACTIV.kBipolar,ACTIV.kLinear):
            cpu=self.agent(3,activation=activation)
            gpu=self.agent(3,'cupy',activation)
            for step in range(6):
                terminal=step % 3 == 2
                a=cpu.update(self.state,step%6,step-3,self.following,done=terminal)
                b=gpu.update(self.state,step%6,step-3,self.following,done=terminal)
                self.assertAlmostEqual(a,b,places=10)
                for x,y in zip(cpu.network.weights,gpu.network.weights):
                    np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-11)
            with TemporaryDirectory() as directory:
                p=Path(directory)/'gpu.npz';gpu.saveWeights(p)
                restored=self.agent(3,'cupy',activation);restored.loadWeights(p)
                self.assertAlmostEqual(gpu.update(self.state,0,1,self.following),
                                       restored.update(self.state,0,1,self.following),places=10)


if __name__=='__main__':unittest.main()
