"""Switch supervisor must never signal a stale PID and must read latest state."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
import unittest
import tempfile
import json
spec=importlib.util.spec_from_file_location('trial_sequence',Path(__file__).with_name('sequence.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class SwitchSafety(unittest.TestCase):
    def test_partial_event_is_retried_without_loss(self):
        with tempfile.TemporaryFile(mode='w+') as f:
            f.write('{"kind":"joy","buttons":[0,');f.flush();f.seek(0)
            self.assertIsNone(m.read_complete_event(f));self.assertEqual(f.tell(),0)
            f.seek(0,2);f.write('1]}\n{"kind":"health"}\n');f.flush();f.seek(0)
            self.assertEqual(m.read_complete_event(f),{'kind':'joy','buttons':[0,1]})
            self.assertEqual(m.read_complete_event(f),{'kind':'health'})
            self.assertIsNone(m.read_complete_event(f))
    def test_all_write_boundaries_preserve_b_event(self):
        line=json.dumps({'kind':'joy','buttons':[0,1]+[0]*19})+'\n'
        for cut in range(1,len(line)):
            with tempfile.TemporaryFile(mode='w+') as f:
                f.write(line[:cut]);f.flush();f.seek(0)
                self.assertIsNone(m.read_complete_event(f))
                f.seek(0,2);f.write(line[cut:]);f.flush();f.seek(0)
                self.assertEqual(m.read_complete_event(f)['buttons'][1],1)
    def test_complete_malformed_record_is_not_silently_ignored(self):
        with tempfile.TemporaryFile(mode='w+') as f:
            f.write('{invalid}\n');f.seek(0)
            with self.assertRaises(json.JSONDecodeError):m.read_complete_event(f)
    def test_reused_pid_not_signalled(self):
        with patch.object(m,'identity',side_effect=AssertionError('PID reused')),patch.object(m.os,'kill') as kill:
            with self.assertRaises(AssertionError):m.stop({'pid':123})
            kill.assert_not_called()
    def test_exited_process_not_signalled(self):
        with patch.object(m,'identity',return_value=False),patch.object(m.os,'kill') as kill:
            m.stop({'pid':123});kill.assert_not_called()
    def test_latest_state_overrides_earlier_walk(self):
        s='[walk] 行走 | buttons\n[WARN] [停止] 操作员中断\n[walk] 停止锁存 | buttons\n'
        self.assertIn('停止锁存',m.walk_state(s));self.assertNotIn(' 行走',m.walk_state(s))
    def test_nonpolicy_lines_not_used_as_walk_state(self):
        self.assertEqual(m.walk_state('[WARN] 候选状态 行走'), '')

if __name__=='__main__':unittest.main()
