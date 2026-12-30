import importlib.util
from pathlib import Path
import unittest
import torch

source=Path(__file__).resolve().parents[2]/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v4/delay.py'
spec=importlib.util.spec_from_file_location('pace_delay_test',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class DelayTests(unittest.TestCase):
    def test_exact_fitter_indexing_and_partial_reset(self):
        delays=[0,1,2,3,4,5,6]
        buffer=module.FixedJointDelay(delays,3,'cpu')
        targets=torch.arange(30*3*7,dtype=torch.float32).reshape(30,3,7)/100
        starts=[0,0,0]
        for step,target in enumerate(targets):
            if step in (4,13):
                row=0 if step==4 else 2
                buffer.reset(torch.tensor([row]));starts[row]=step
            output=buffer.compute(target)
            expected=torch.tensor([[targets[max(step-d,starts[e]),e,j] for j,d in enumerate(delays)] for e in range(3)])
            torch.testing.assert_close(output,expected,rtol=0,atol=0)
            torch.testing.assert_close(target,targets[step],rtol=0,atol=0)

    def test_zero_delay_and_full_reset(self):
        buffer=module.FixedJointDelay([0,0],2,'cpu')
        for step in range(10):
            x=torch.randn(2,2)
            if step==4:buffer.reset()
            torch.testing.assert_close(buffer.compute(x),x,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
