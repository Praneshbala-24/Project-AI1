"""Module 5.4 - Tamil / English language identification (Unicode-script based)."""
from typing import Dict

TAMIL_RANGE = (0x0B80, 0x0BFF)


def script_fractions(text: str) -> Dict[str, float]:
    ta = en = 0
    for ch in text:
        cp = ord(ch)
        if TAMIL_RANGE[0] <= cp <= TAMIL_RANGE[1]:
            ta += 1
        elif ch.isascii() and ch.isalpha():
            en += 1
    total = ta + en
    if total == 0:
        return {"ta": 0.0, "en": 0.0}
    return {"ta": ta / total, "en": en / total}


def detect_language(text: str, threshold: float = 0.6) -> str:
    """Return 'ta', 'en', 'mixed' or 'unknown'. Tamil and Latin scripts are disjoint, so the
    script ratio is a reliable detector for the two supported languages."""
    f = script_fractions(text or "")
    if f["ta"] == 0 and f["en"] == 0:
        return "unknown"
    if f["ta"] >= threshold:
        return "ta"
    if f["en"] >= threshold:
        return "en"
    return "mixed"
