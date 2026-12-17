"""Module 5.10 - dynamic evidence retrieval over a local, time-indexed evidence corpus.

Passages are embedded with character n-gram TF-IDF vectors (language-agnostic script handling, no
download needed) and ranked by cosine similarity r_ij (Eq. 3.2). Retrieval is restricted to the
language of the claim (cross-lingual retrieval would need a multilingual sentence encoder)."""
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import config as C
from .normalization import normalize_text


@dataclass
class Passage:
    passage_id: str
    text: str
    pub_date: str
    source: str
    verification_ref: str
    language: str
    relevance: float


class EvidenceRetriever:
    def __init__(self, corpus: pd.DataFrame):
        self.corpus = corpus.reset_index(drop=True)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.matrix = self.vec.fit_transform(self.corpus["text"].map(normalize_text))

    def retrieve(self, claim: str, language: str, n_candidates: int = 10, floor: float = 0.12) -> List[Passage]:
        q = self.vec.transform([normalize_text(claim)])
        sims = (self.matrix @ q.T).toarray().ravel()
        mask = (self.corpus["language"].values == language)
        sims = np.where(mask, sims, -1.0)
        order = np.argsort(-sims)[:n_candidates]
        out = []
        for i in order:
            if sims[i] < floor:
                break
            r = self.corpus.iloc[i]
            out.append(Passage(r.passage_id, r.text, r.pub_date, r.source, r.verification_ref, r.language, float(sims[i])))
        return out
