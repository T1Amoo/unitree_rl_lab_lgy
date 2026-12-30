"""Position targets delayed at physics cadence, independently for each joint."""
import numpy as np


class JointCommandDelay:
    def __init__(self, delays, *, max_steps=6):
        values = np.asarray(delays)
        if values.ndim != 1 or values.dtype.kind not in 'iu' or np.any((values < 0) | (values > max_steps)):
            raise ValueError(f'Expected integer joint delays in 0..{max_steps} physics steps')
        self.delays = values.astype(np.int64)
        self.columns = np.arange(len(values))
        self.buffer = np.zeros((int(values.max()) + 1, len(values)), np.float32)
        self.pointer = 0

    def reset(self, initial):
        self.buffer[:] = initial
        self.pointer = 0

    def compute(self, target):
        if np.asarray(target).shape != self.delays.shape or not np.isfinite(target).all():
            raise ValueError('Invalid joint command')
        self.buffer[self.pointer] = target
        output = self.buffer[(self.pointer - self.delays) % len(self.buffer), self.columns].copy()
        self.pointer = (self.pointer + 1) % len(self.buffer)
        return output
