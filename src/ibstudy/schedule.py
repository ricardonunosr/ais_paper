"""One-cycle LR / momentum schedule as a function of *epoch progress*.

The official InfoBatch example rebuilds torch's OneCycleLR every epoch with the current
number of steps, so the schedule follows epoch progress rather than step count. We compute
the same thing directly: progress = (epoch + step / steps_this_epoch) / epochs.
Matches OneCycleLR(anneal_strategy='cos', cycle_momentum=True, base_momentum=0.85,
max_momentum=0.95).
"""

import math


def _cos(start, end, pct):
    return end + (start - end) / 2.0 * (math.cos(math.pi * pct) + 1)


class OneCycle:
    def __init__(self, optimizer, max_lr, epochs, div_factor=25.0, final_div=1e4, pct_start=0.3,
                 base_momentum=0.85, max_momentum=0.95):
        self.opt = optimizer
        self.max_lr = max_lr
        self.init_lr = max_lr / div_factor
        self.min_lr = self.init_lr / final_div
        self.epochs = epochs
        self.pct_start = pct_start
        self.base_m, self.max_m = base_momentum, max_momentum

    def set(self, epoch: int, step: int, steps_this_epoch: int):
        p = (epoch + step / max(steps_this_epoch, 1)) / self.epochs
        if p <= self.pct_start:
            q = p / self.pct_start
            lr = _cos(self.init_lr, self.max_lr, q)
            m = _cos(self.max_m, self.base_m, q)
        else:
            q = (p - self.pct_start) / (1 - self.pct_start)
            lr = _cos(self.max_lr, self.min_lr, q)
            m = _cos(self.base_m, self.max_m, q)
        for g in self.opt.param_groups:
            g["lr"] = lr
            g["momentum"] = m
        return lr
