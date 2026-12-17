"""One-command pipeline:  python run.py [--skip-train]
1) dataset preparation  2) training (3 ablations x seeds)  3) evaluation + figures  4) sample predictions."""
import argparse, json
from modules import dataset_preparation
import config as C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-train", action="store_true"); a = ap.parse_args()
    dataset_preparation.main()
    if not a.skip_train:
        from training import train; train.main()
    from training import evaluate; evaluate.main()
    from training.predict import Predictor
    import pandas as pd
    p = Predictor(); df = pd.read_csv(C.PROCESSED_DIR / "processed.csv"); te = df[df.split == "test"]
    out = []
    for lang in C.LANGUAGES:
        for lab in C.LABELS:
            r = te[(te.language == lang) & (te.label == lab)].iloc[0]
            res = p.predict(r.headline, r.body, r.source, r.pub_date)
            out.append(dict(article_id=r.article_id, language=lang, true_label=lab, headline=r.headline,
                            predicted=res["label"], confidence=res["confidence"], calibrated=res["calibrated_probs"],
                            raw=res["raw_probs"], evidence_vector=res["evidence_vector"], attention=res["attention"],
                            evidence_status=res["evidence"]["status"]))
    (C.OUTPUT_DIR / "sample_predictions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sample predictions written")


if __name__ == "__main__":
    main()
