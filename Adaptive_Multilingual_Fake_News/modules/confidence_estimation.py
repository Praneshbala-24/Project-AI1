"""Module 5.16 - confidence estimation: raw softmax vs temperature-scaled probabilities (Eq. 3.11)."""
import numpy as np
import torch


def softmax(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(val_logits, val_labels, grid=np.linspace(0.3, 5.0, 236)):
    """T minimising validation NLL (grid search; robust and dependency-free)."""
    y = np.asarray(val_labels)
    best, bt = 1e9, 1.0
    for T in grid:
        p = softmax(val_logits, T)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best:
            best, bt = nll, T
    return float(bt)


def expected_calibration_error(probs, labels, bins=10):
    probs = np.asarray(probs); labels = np.asarray(labels)
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(float)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)
