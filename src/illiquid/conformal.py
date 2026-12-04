"""Normalised split conformal prediction with online adaptation (ACI)."""
from __future__ import annotations

import math
from collections import deque

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if n is too small."""
    s = np.sort(np.asarray(scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-9)
    if k > len(s):
        return math.inf
    return float(s[max(k, 1) - 1])


class AdaptiveConformal:
    """Rolling score window plus Gibbs-Candes alpha update, applied once per day."""

    def __init__(self, scores, alpha: float, gamma: float = 0.05, window: int = 1500,
                 adapt: bool = True):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.target, self.alpha_t, self.gamma, self.adapt = alpha, alpha, gamma, adapt
        self.scores = deque(scores, maxlen=window)
        self._max_seen = max(self.scores)

    def quantile(self) -> float:
        # alpha_t may drift outside (0,1); clip, and stay finite for serving.
        a = min(max(self.alpha_t, 0.005), 0.995)
        q = conformal_quantile(self.scores, a)
        return q if math.isfinite(q) else self._max_seen

    def update(self, day_scores, q_used: float):
        if not self.adapt or len(day_scores) == 0:
            return
        miss = float(np.mean(np.asarray(day_scores) > q_used))
        self.alpha_t += self.gamma * (self.target - miss)
        self.scores.extend(day_scores)
        self._max_seen = max(self._max_seen, max(day_scores))
