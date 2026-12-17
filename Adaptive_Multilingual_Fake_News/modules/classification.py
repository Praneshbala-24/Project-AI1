"""Module 5.15 - decision helpers for the three-class output."""
import numpy as np
import config as C


def decide(probs):
    """probs: length-3 array -> (label, index)."""
    i = int(np.argmax(probs))
    return C.LABELS[i], i


def probabilities_to_dict(probs):
    return {l: float(p) for l, p in zip(C.LABELS, probs)}
