"""Predictions for hand-typed inputs that are NOT in the corpus (no ground truth)."""
import json
from training.predict import Predictor
import config as C
CASES = [
 ("en_custom_matching", "10 new bus services to start in Salem district",
  "The State Transport Corporation announced that 10 new bus services will start in Salem district. The services will connect villages with the town centre.", "Kaveri Chronicle (demo)", "2026-12-30"),
 ("en_custom_no_evidence", "Local council plants trees along the riverfront",
  "The local council said it planted 500 trees along the riverfront last week as part of a greening drive.", None, "2026-12-30"),
 ("ta_custom_numeric_change", "சேலம் மாவட்டத்தில் 100 புதிய பேருந்து சேவைகள் தொடக்கம்",
  "அரசுப் போக்குவரத்துக் கழகம் சேலம் மாவட்டத்தில் 100 புதிய பேருந்து சேவைகளை தொடங்குவதாக அறிவித்தது. புதிய சேவைகள் கிராமப் பகுதிகளை நகரத்துடன் இணைக்கும்.", "QuickBuzz Feed (demo)", "2026-12-30"),
]
if __name__ == "__main__":
    p = Predictor(); out = []
    for k, h, b, s, c in CASES:
        r = p.predict(h, b, s, c)
        out.append(dict(case=k, headline=h, source=s, cutoff=c, language=r["language"], predicted=r["label"],
                        confidence=round(r["confidence"], 3), calibrated=r["calibrated_probs"], raw=r["raw_probs"],
                        evidence_status=r["evidence"]["status"], evidence_vector=r["evidence_vector"], attention=r["attention"]))
        print(k, r["label"], round(r["confidence"], 3), r["evidence"]["status"], {a: round(v, 2) for a, v in r["attention"].items()})
    (C.OUTPUT_DIR / "custom_predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
