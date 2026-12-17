"""Evidence stream: claims -> retrieval -> temporal filter -> consistency -> evidence vector v_i (Eq. 3.4)."""
from dataclasses import dataclass, field
from typing import List
import numpy as np
import pandas as pd

import config as C
from modules.claim_extraction import extract_claims
from modules.evidence_retrieval import EvidenceRetriever
from modules.temporal_assessment import filter_eligible
from modules.evidence_consistency import assess, LABELS
from modules.headline_consistency import headline_body_coherence

EVID_DIM = 10   # run 1 used 8 (no headline-body coherence features)


@dataclass
class EvidenceResult:
    vector: np.ndarray                    # EVID_DIM features (zeros when mask == 0)
    mask: float                           # m_i2 : 1 if eligible evidence exists
    pairs: List[dict] = field(default_factory=list)      # claim-level attribution records
    excluded_late: List[dict] = field(default_factory=list)
    n_claims: int = 0


class EvidenceModel:
    def __init__(self, corpus: pd.DataFrame = None):
        if corpus is None:
            corpus = pd.read_csv(C.EVIDENCE_CORPUS)
        self.retriever = EvidenceRetriever(corpus)

    def run(self, headline: str, body: str, language: str, cutoff: str) -> EvidenceResult:
        claims = extract_claims(headline, body)
        pairs, late_all = [], []
        for claim in claims:
            cands = self.retriever.retrieve(claim, language)
            elig, late = filter_eligible(cands, cutoff, C.TOP_K)
            late_all += [dict(claim=claim, passage_id=p.passage_id, pub_date=p.pub_date, relevance=p.relevance) for p in late]
            if not elig:
                continue
            top = elig[0]                                   # best eligible passage per claim
            a = assess(claim, top.text, top.relevance)
            pairs.append(dict(claim=claim, passage_id=top.passage_id, passage=top.text, pub_date=top.pub_date,
                              source=top.source, verification_ref=top.verification_ref, relevance=top.relevance,
                              p_support=float(a["p"][0]), p_contradiction=float(a["p"][1]), p_insufficient=float(a["p"][2]),
                              label=a["label"], coverage=a["coverage"], numeric_mismatch=a["numeric_mismatch"],
                              unmatched=a["unmatched"], alternatives=[x.passage_id for x in elig[1:]]))
        hb = headline_body_coherence(headline, body)          # internal coherence, independent of external evidence
        if not pairs:
            z = np.zeros(EVID_DIM, np.float32); z[8:10] = hb
            return EvidenceResult(z, 0.0, [], late_all, len(claims))
        r = np.array([p["relevance"] for p in pairs], dtype=np.float32)
        w = r / r.sum()
        P = np.array([[p["p_support"], p["p_contradiction"], p["p_insufficient"]] for p in pairs], dtype=np.float32)
        v = (w[:, None] * P).sum(0)                                     # Eq. 3.4
        feats = np.concatenate([v, [r.mean(), r.max(),
                                    np.mean([p["label"] == "support" for p in pairs]),
                                    np.mean([p["numeric_mismatch"] for p in pairs]),
                                    len(pairs) / max(len(claims), 1)], hb]).astype(np.float32)
        return EvidenceResult(feats, 1.0, pairs, late_all, len(claims))
