"""Module 5.11 - temporal relevance assessment (Eq. 3.5): g_ij = 1[t_j <= tau_i]."""
import datetime as dt
from typing import List, Tuple


def _d(x):
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x)[:10])


def is_eligible(passage_date, cutoff) -> bool:
    return _d(passage_date) <= _d(cutoff)


def filter_eligible(passages: list, cutoff, k: int) -> Tuple[list, list]:
    """Return (eligible top-k, excluded-as-too-late). Passages are assumed rank-ordered."""
    ok, late = [], []
    for p in passages:
        (ok if is_eligible(p.pub_date, cutoff) else late).append(p)
    return ok[:k], late
