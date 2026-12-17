"""Module 5.6 - synthetic misinformation generation (controlled, labelled modifications).

Every derived record carries `synthetic_type`, so it can never be reported as observed misinformation.
Misleading : numeric_alteration | temporal_modification | headline_body_mismatch
Fabricated : entity_substitution | invented_claim
"""
import random
from . import templates as T


def _fmt(lang, kind, field, slots):
    bank = T.EN if lang == "en" else T.TA
    return bank[kind][field].format(**slots)


def _alter_number(n, kind, rng):
    lo, hi, step = T.N_RANGE[kind]
    for _ in range(20):
        m = int(n * rng.choice([2, 3, 5, 10])) if rng.random() < 0.6 else max(1, int(n / rng.choice([2, 3])))
        if m != n:
            return m
    return n + step * 7


def numeric_alteration(lang, kind, slots, rng):
    s = dict(slots); s["n"] = _alter_number(slots["n"], kind, rng)
    return _fmt(lang, kind, "headline", s), _fmt(lang, kind, "body", s), "numeric_alteration"


def temporal_modification(lang, kind, slots, shifted_dates, rng):
    s = dict(slots); s["date"], s["date2"] = shifted_dates
    return _fmt(lang, kind, "headline", s), _fmt(lang, kind, "body", s), "temporal_modification"


def headline_body_mismatch(lang, kind, slots, rng):
    return _fmt(lang, kind, "exag", slots), _fmt(lang, kind, "body", slots), "headline_body_mismatch"


def entity_substitution(lang, kind, slots, other_place, rng):
    s = dict(slots); s["place"] = other_place
    return _fmt(lang, kind, "headline", s), _fmt(lang, kind, "body", s), "entity_substitution"


def invented_claim(lang, slots, rng):
    bank = T.EN_FAB if lang == "en" else T.TA_FAB
    items = T.EN_ITEMS if lang == "en" else T.TA_ITEMS
    things = T.EN_THINGS if lang == "en" else T.TA_THINGS
    probs = T.EN_PROBLEMS if lang == "en" else T.TA_PROBLEMS
    t = rng.choice(bank)
    s = dict(slots, item=rng.choice(items), thing=rng.choice(things), problem=rng.choice(probs))
    return t["headline"].format(**s), t["body"].format(**s), "invented_claim"
