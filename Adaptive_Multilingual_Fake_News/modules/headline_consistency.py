"""Headline-article coherence (paper Sec. 3.10 'headline-body mismatch').

Internal check, independent of external evidence: how much of the headline's content is supported by
the article body (token coverage) and whether headline numbers appear in the body."""
import re
from .evidence_consistency import tokens, _match, _NUM


def headline_body_coherence(headline: str, body: str):
    htoks = [t for t in tokens(headline) if not _NUM.fullmatch(t)]
    btoks = set(tokens(body))
    cover = (sum(_match(t, btoks) for t in htoks) / len(htoks)) if htoks else 1.0
    hn, bn = set(_NUM.findall(headline)), set(_NUM.findall(body))
    num_ok = 1.0 if (not hn or hn.issubset(bn)) else 0.0
    return [float(cover), num_ok]
