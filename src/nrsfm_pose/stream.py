"""Causal handling of short detector gaps and timestamped display smoothing."""

import numpy as np


class KeypointState:
    def __init__(self, max_gap=3):
        self.max_gap = max_gap
        self.last = None
        self.gaps = None

    def update(self, points, confidence, threshold=0.15):
        points = np.asarray(points, np.float32).copy()
        valid = np.isfinite(points).all(-1) & (np.asarray(confidence) >= threshold)
        if self.last is None or self.last.shape != points.shape:
            self.last = np.full_like(points, np.nan)
            self.gaps = np.full(points.shape[:-1], self.max_gap + 1)
        self.gaps = np.where(valid, 0, self.gaps + 1)
        fill = ~valid & (self.gaps <= self.max_gap) & np.isfinite(self.last).all(-1)
        points[fill] = self.last[fill]
        self.last[valid] = points[valid]
        if not np.all(valid | fill):
            return None, float(fill.mean())
        return points, float(fill.mean())


class OneEuroFilter:
    def __init__(self, cutoff=1.5, beta=0.05):
        self.cutoff, self.beta = cutoff, beta
        self.value = self.derivative = self.time = None

    def update(self, value, timestamp):
        value = np.asarray(value, np.float32)
        if self.value is None or timestamp <= self.time:
            self.value, self.derivative, self.time = (
                value.copy(),
                np.zeros_like(value),
                timestamp,
            )
            return value
        dt = max(timestamp - self.time, 1e-4)
        alpha_d = 1 / (1 + 1 / (2 * np.pi * dt))
        derivative = (
            alpha_d * (value - self.value) / dt + (1 - alpha_d) * self.derivative
        )
        cutoff = self.cutoff + self.beta * np.abs(derivative)
        alpha = 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
        self.value = alpha * value + (1 - alpha) * self.value
        self.derivative, self.time = derivative, timestamp
        return self.value.copy()
