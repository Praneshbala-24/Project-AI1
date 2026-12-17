"""Inference: Predictor.predict(headline, body, source, cutoff) -> full analysis dictionary."""
import datetime as dt
import json
import numpy as np
import torch

import config as C
from models.transformer_encoder import CharTokenizer
from models.classifier import FakeNewsVerifier
from models.evidence_model import EvidenceModel
from modules.normalization import normalize_text
from modules.language_detection import detect_language
from modules.source_credibility import credibility_vector, describe
from modules.confidence_estimation import softmax
from modules.classification import decide, probabilities_to_dict
from modules.evidence_attribution import build_report

SOURCE_NAMES = ["encoder (semantic)", "evidence", "source credibility"]


class Predictor:
    def __init__(self):
        meta = json.load(open(C.ARTIFACT_DIR / "meta.json", encoding="utf-8"))
        self.meta = meta
        self.tok = CharTokenizer(meta["vocab"])
        self.T = meta["temperature"]
        self.model = FakeNewsVerifier(len(self.tok), meta["encoder_mode"])
        self.model.load_state_dict(torch.load(C.ARTIFACT_DIR / "model.pt", map_location="cpu"))
        self.model.eval()
        self.evidence = EvidenceModel()

    def predict(self, headline, body, source=None, cutoff=None):
        headline, body = normalize_text(headline), normalize_text(body)
        lang = detect_language(headline + " " + body)
        cutoff = cutoff or dt.date.today().isoformat()
        ev = self.evidence.run(headline, body, lang if lang in C.LANGUAGES else "en", str(cutoff))
        cred, cm = credibility_vector(source) if source else credibility_vector("")
        mask = torch.tensor([[1.0, ev.mask, cm]])
        ids = torch.tensor([self.tok.encode(headline, body)])
        with torch.no_grad():
            logits, alpha = self.model(ids, torch.tensor(ev.vector[None]), torch.tensor(cred[None]), mask)
        logits = logits.numpy()[0]
        raw, cal = softmax(logits, 1.0), softmax(logits, self.T)
        label, idx = decide(cal)
        report = build_report(ev.pairs, ev.excluded_late, ev.mask)
        res = dict(language=lang, label=label, confidence=float(cal[idx]), raw_probs=probabilities_to_dict(raw),
                   calibrated_probs=probabilities_to_dict(cal), temperature=self.T,
                   attention=dict(zip(SOURCE_NAMES, map(float, alpha.numpy()[0]))),
                   evidence=report, evidence_vector=dict(zip(["support", "contradiction", "insufficient"],
                                                             map(float, ev.vector[:3]))),
                   source=describe(source or ""), cutoff=str(cutoff), n_claims=ev.n_claims)
        res["summary"] = summarise(res)
        return res


def summarise(r):
    p = r["calibrated_probs"]
    s = f"Predicted class: {r['label']} (calibrated confidence {r['confidence']*100:.1f}%). "
    if r["evidence"]["status"] != "evidence available":
        s += "No eligible evidence was retrieved, so the evidence stream was masked and the decision rests on the text and source indicators only; this is not a fact-check. "
    else:
        v = r["evidence_vector"]
        s += (f"Evidence consistency across {len(r['evidence']['items'])} claim(s): support {v['support']*100:.0f}%, "
              f"contradiction {v['contradiction']*100:.0f}%, insufficient {v['insufficient']*100:.0f}%. ")
    if r["evidence"].get("excluded_after_cutoff"):
        s += f"{len(r['evidence']['excluded_after_cutoff'])} passage(s) dated after the assessment cutoff were excluded. "
    s += "Source credibility is an auxiliary indicator only and does not decide the class."
    return s
