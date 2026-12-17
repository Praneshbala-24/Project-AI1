"""Module 5.2 / 5.3 - reproducible construction of the SYNTHETIC demonstration corpus, evidence
corpus and group-aware partitions.  Run:  python -m modules.dataset_preparation"""
import random
import datetime as dt
import pandas as pd

import config as C
from . import templates as T
from . import synthetic_generation as G
from .preprocessing import preprocess_dataframe

SOURCES = [  # name, tier, reliability, independence, verified_history, audit_recency   (all fictional)
    ("Kaveri Chronicle (demo)", "high", 0.88, 0.80, 0.92, 0.90),
    ("Pothigai Times (demo)", "high", 0.82, 0.75, 0.88, 0.85),
    ("Nilgiri Dispatch (demo)", "high", 0.78, 0.70, 0.85, 0.80),
    ("Coastline Gazette (demo)", "mid", 0.60, 0.55, 0.62, 0.55),
    ("Local Digest (demo)", "mid", 0.52, 0.50, 0.55, 0.50),
    ("Viral Forward Hub (demo)", "low", 0.25, 0.20, 0.22, 0.20),
    ("QuickBuzz Feed (demo)", "low", 0.30, 0.25, 0.28, 0.30),
    ("TN Whisper Blog (demo)", "low", 0.20, 0.15, 0.18, 0.15),
    ("Unverified Forward (demo)", "low", 0.10, 0.10, 0.10, 0.10),
]
TIER_P = {"Authentic": (0.60, 0.25, 0.15), "Misleading": (0.30, 0.30, 0.40), "Fabricated": (0.15, 0.25, 0.60)}
EVIDENCE_SOURCE = "Official Notice Archive (demo)"


def _fmt_date(d, lang):
    m = (T.MONTHS_EN if lang == "en" else T.MONTHS_TA)[d.month - 1]
    return f"{d.day} {m} {d.year}"


def _pick_source(label, rng):
    tier = rng.choices(["high", "mid", "low"], weights=TIER_P[label])[0]
    return rng.choice([s for s in SOURCES if s[1] == tier])[0]


def build_corpus(seed=C.SEED):
    rng = random.Random(seed)
    rows, evid = [], []
    aid = 0
    for lang in C.LANGUAGES:
        places = T.PLACES_EN if lang == "en" else T.PLACES_TA
        bank = T.EN if lang == "en" else T.TA
        kinds = list(bank)
        for g in range(C.GROUPS_PER_LANGUAGE):
            gid = f"G-{lang.upper()}-{g:03d}"
            kind = kinds[g % len(kinds)]
            place = rng.choice(places)
            other = rng.choice([p for p in places if p != place])
            lo, hi, step = T.N_RANGE[kind]
            n = rng.randrange(lo, hi + 1, step)
            pub = dt.date(2025, 6, 1) + dt.timedelta(days=rng.randrange(0, 500))
            ev_date = pub + dt.timedelta(days=rng.randrange(-3, 1))      # official notice precedes article
            ev_date2 = ev_date + dt.timedelta(days=rng.randrange(4, 25)) # event/start date
            d1, d2 = _fmt_date(ev_date, lang), _fmt_date(ev_date2, lang)
            slots = dict(place=place, n=n, date=d1, date2=d2)
            evidence_text = bank[kind]["evidence"].format(**slots)
            ref = f"REF-{lang.upper()}-{g:03d}"

            r = rng.random()
            withheld = r < C.EVIDENCE_WITHHELD_RATE
            late = (not withheld) and r < C.EVIDENCE_WITHHELD_RATE + C.EVIDENCE_LATE_RATE
            ev_pub = ev_date + dt.timedelta(days=rng.randrange(6, 20)) if late else ev_date
            if not withheld:
                evid.append(dict(passage_id=f"P-{lang.upper()}-{g:03d}", language=lang, text=evidence_text,
                                 pub_date=ev_pub.isoformat(), source=EVIDENCE_SOURCE, verification_ref=ref,
                                 origin_group=gid, record_origin="synthetic-demonstration"))
            ev_col = "" if withheld else evidence_text

            def add(label, headline, body, stype, base):
                nonlocal aid
                aid += 1
                rows.append(dict(article_id=f"A-{aid:05d}", group_id=gid, language=lang, headline=headline,
                                 body=body, label=label, pub_date=pub.isoformat(),
                                 source=_pick_source(label, rng), verification_reference=ref if not withheld else "",
                                 evidence_text=ev_col, synthetic_type=stype,
                                 record_origin="synthetic-base" if base else "synthetic-derivative",
                                 event_kind=kind))

            # original (authentic) record
            add("Authentic", bank[kind]["headline"].format(**slots), bank[kind]["body"].format(**slots), "none", True)
            # misleading derivative
            mk = rng.choice(["numeric", "temporal", "mismatch"])
            if mk == "numeric":
                h, b, st = G.numeric_alteration(lang, kind, slots, rng)
            elif mk == "temporal":
                old = pub - dt.timedelta(days=rng.randrange(200, 700))
                h, b, st = G.temporal_modification(lang, kind, slots,
                           (_fmt_date(old, lang), _fmt_date(old + dt.timedelta(days=rng.randrange(4, 25)), lang)), rng)
            else:
                h, b, st = G.headline_body_mismatch(lang, kind, slots, rng)
            add("Misleading", h, b, st, False)
            # fabricated derivative
            if rng.random() < 0.5:
                h, b, st = G.entity_substitution(lang, kind, slots, other, rng)
            else:
                h, b, st = G.invented_claim(lang, dict(place=place, n=rng.choice([5, 8, 12, 20, 35]), date=d1), rng)
            add("Fabricated", h, b, st, False)
    df = pd.DataFrame(rows)
    ev = pd.DataFrame(evid)
    return df, ev


def assign_splits(df, seed=C.SEED):
    """Partition by group_id (stratified by language) so a base article and ALL its derivatives
    stay in the same partition."""
    rng = random.Random(seed)
    split_of = {}
    for lang in C.LANGUAGES:
        gids = sorted(df.loc[df.language == lang, "group_id"].unique())
        rng.shuffle(gids)
        n = len(gids); n_tr = int(round(n * C.SPLIT["train"])); n_va = int(round(n * C.SPLIT["val"]))
        for i, g in enumerate(gids):
            split_of[g] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    df = df.copy(); df["split"] = df["group_id"].map(split_of)
    return df


def write_sources():
    pd.DataFrame(SOURCES, columns=["source", "tier", "reliability", "independence",
                                   "verified_history", "audit_recency"]).to_csv(C.SOURCES_FILE, index=False)


def main():
    raw, ev = build_corpus()
    raw.to_csv(C.RAW_DIR / "raw_generated.csv", index=False, encoding="utf-8-sig")
    clean, removed = preprocess_dataframe(raw)
    clean = assign_splits(clean)
    # leakage check
    chk = clean.groupby("group_id")["split"].nunique()
    assert (chk == 1).all(), "group leakage detected"
    clean.to_csv(C.PROCESSED_DIR / "processed.csv", index=False, encoding="utf-8-sig")
    clean.to_csv(C.SAMPLE_DATASET, index=False, encoding="utf-8-sig")
    ev.to_csv(C.EVIDENCE_CORPUS, index=False, encoding="utf-8-sig")
    write_sources()
    print(f"records={len(clean)} duplicates_removed={removed} evidence_passages={len(ev)}")
    print(clean.groupby(["split", "language", "label"]).size().unstack(fill_value=0))
    return clean, ev


if __name__ == "__main__":
    main()
