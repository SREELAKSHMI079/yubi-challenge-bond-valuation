"""Nelson-Siegel government curve with fixed decay (linear least squares, deterministic)."""
from __future__ import annotations

import numpy as np

TAU = 2.0


def _basis(tenor):
    x = np.maximum(np.asarray(tenor, dtype=float), 1.0 / 365) / TAU
    slope = (1 - np.exp(-x)) / x
    return np.stack([np.ones_like(x), slope, slope - np.exp(-x)], axis=-1)


class Curve:
    def __init__(self, beta):
        self.beta = np.asarray(beta, dtype=float)

    @classmethod
    def fit(cls, tenors, yields) -> "Curve":
        if len(set(tenors)) < 3:
            raise ValueError("need at least 3 distinct tenors to fit a curve")
        beta, *_ = np.linalg.lstsq(_basis(tenors), np.asarray(yields, float), rcond=None)
        return cls(beta)

    def __call__(self, tenor: float) -> float:
        return float(_basis(tenor) @ self.beta)
