import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ViewProgress:
    loss_ema: Optional[float] = None
    draws: int = 0
    updates: int = 0


class RefinementGate:
    """Skip low-loss draws late in refinement, with global and per-camera update floors."""

    def __init__(self, warmup=500):
        self.warmup = warmup
        self.views = {}
        self.draws = self.updates = 0
        self.warmup_comparisons = self.warmup_high_loss = 0

    def use_backward(self, view_id, loss):
        view = self.views.setdefault(view_id, ViewProgress())
        self.draws += 1
        view.draws += 1
        finite = math.isfinite(loss)
        has_history = finite and view.loss_ema is not None
        high_loss = not has_history or loss > view.loss_ema + 1e-8
        if finite:
            view.loss_ema = 0.95 * view.loss_ema + 0.05 * loss if has_history else loss

        if self.draws <= self.warmup:
            self.warmup_comparisons += int(has_history)
            self.warmup_high_loss += int(has_history and high_loss)
            update = True
        else:
            floor = 0.5 + 0.5 * self.warmup_high_loss / max(1, self.warmup_comparisons)
            update = (high_loss or self.updates < math.ceil(floor * self.draws)
                      or view.updates < math.ceil(0.5 * view.draws))
        if update:
            self.updates += 1
            view.updates += 1
        return update
