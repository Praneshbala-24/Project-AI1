"""Module 5.13 - source credibility indicators (AUXILIARY features, never a verdict)."""
import numpy as np
import pandas as pd
import config as C

FEATURES = ["reliability", "independence", "verified_history", "audit_recency"]
_table = None


def _load():
    global _table
    if _table is None:
        _table = pd.read_csv(C.SOURCES_FILE).set_index("source")
    return _table


def source_names():
    return list(_load().index)


def credibility_vector(source: str):
    """Return (s_i, mask). Unknown / unspecified source -> neutral vector and mask 0, so the fusion
    layer ignores the credibility stream instead of guessing."""
    t = _load()
    if source in t.index:
        return t.loc[source, FEATURES].to_numpy(dtype=np.float32), 1.0
    return np.full(len(FEATURES), 0.5, dtype=np.float32), 0.0


def describe(source: str) -> dict:
    t = _load()
    if source in t.index:
        r = t.loc[source]
        return dict(source=source, tier=r["tier"], **{f: float(r[f]) for f in FEATURES})
    return dict(source=source or "Unknown", tier="unknown")
