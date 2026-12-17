"""Module 5.12 - claim-level evidence consistency: support / contradiction / insufficient.

A multilingual NLI model would normally supply p(l | c, e) (Eq. 3.3). No pretrained NLI weights are
available offline, so this prototype uses a transparent lexical-numeric consistency estimator:
  * relevance gate  -> mass assigned to 'insufficient'  (missing / unrelated evidence is NOT a contradiction)
  * numeric check   -> numbers / dates in the claim must appear in the passage
  * token coverage  -> share of the claim's content tokens that the passage (prefix-)matches
"""
import re
from typing import Tuple
import numpy as np
import config as C

LABELS = ["support", "contradiction", "insufficient"]
_NUM = re.compile(r"\d+(?:\.\d+)?")
_STOP = set("the a an of in on at to for and or is are was were will be by with from that this as it its has have had "
            "said says announced new all any not no been being than then their there which who whom into over under "
            "என்று அன்று ஒரு இந்த அந்த மற்றும் உள்ள என்பது ஆகும் அவர் அவர்கள்".split())
_PUNCT = ".,;:!?()[]{}\"'‘’“”।-–—"


def tokens(text: str):
    toks = [t.strip(_PUNCT).lower() for t in text.split()]
    return [t for t in toks if t and t not in _STOP]


def _match(tok: str, passage_toks: set) -> bool:
    if tok in passage_toks:
        return True
    if len(tok) >= 5:
        return any(p.startswith(tok[:5]) for p in passage_toks if len(p) >= 5)
    return False


def assess(claim: str, passage: str, relevance: float) -> dict:
    ctoks = [t for t in tokens(claim) if not _NUM.fullmatch(t)]
    ptoks = set(tokens(passage))
    cnums, pnums = set(_NUM.findall(claim)), set(_NUM.findall(passage))
    cover = (sum(_match(t, ptoks) for t in ctoks) / len(ctoks)) if ctoks else 0.0
    num_mismatch = bool(cnums) and not cnums.issubset(pnums)
    p_ins = 1.0 - float(np.clip((relevance - C.REL_FLOOR) / (C.REL_FULL - C.REL_FLOOR), 0, 1))
    support_share = (cover ** 2) * (0.1 if num_mismatch else 1.0)
    p_sup = (1 - p_ins) * support_share
    p_con = (1 - p_ins) * (1 - support_share)
    p = np.array([p_sup, p_con, p_ins], dtype=np.float32)
    return dict(p=p, label=LABELS[int(p.argmax())], coverage=cover, numeric_mismatch=num_mismatch,
                unmatched=[t for t in ctoks if not _match(t, ptoks)][:6])
