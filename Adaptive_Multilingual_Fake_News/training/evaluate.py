"""Evaluation + figures from the ACTUAL executed run.  python -m training.evaluate"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, roc_curve, brier_score_loss)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import config as C
from modules.confidence_estimation import softmax, expected_calibration_error

PAL = {"Authentic": "#2E7D6B", "Misleading": "#D98E04", "Fabricated": "#B5384A"}
BLUE = "#2F5D9E"; GREY = "#8A94A6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.bbox": "tight"})


def specificity_macro(cm):
    sp = []
    for c in range(cm.shape[0]):
        tn = cm.sum() - cm[c].sum() - cm[:, c].sum() + cm[c, c]
        fp = cm[:, c].sum() - cm[c, c]
        sp.append(tn / (tn + fp) if tn + fp else 0.0)
    return float(np.mean(sp))


def metrics(y, probs):
    pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    try:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        auc = float("nan")
    return dict(accuracy=accuracy_score(y, pred), precision_macro=p, recall_macro=r, f1_macro=f,
                roc_auc_ovr=auc, specificity_macro=specificity_macro(cm), n=len(y))


def main():
    R = pickle.load(open(C.ARTIFACT_DIR / "results.pkl", "rb"))
    res, te, y = R["results"], R["test"].copy(), R["y_test"]
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    modes = ["text_only", "text_evidence", "full_fusion"]
    seeds = sorted({s for (_, s) in res})
    rows = []
    for (mode, seed), d in res.items():
        pr = softmax(d["test_logits"], d["T"])
        raw = softmax(d["test_logits"], 1.0)
        m = metrics(y, pr); m.update(mode=mode, seed=seed, T=d["T"], ece_raw=expected_calibration_error(raw, y),
                                     ece_calibrated=expected_calibration_error(pr, y))
        rows.append(m)
    allm = pd.DataFrame(rows)

    # --- TF-IDF logistic-regression baseline (text only), same split
    tr = pd.read_csv(C.PROCESSED_DIR / "processed.csv"); trn = tr[tr.split == "train"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    Xtr = vec.fit_transform(trn.headline + " " + trn.body); Xte = vec.transform(te.headline + " " + te.body)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, trn.label.map(C.LABEL2ID))
    bl = metrics(y, lr.predict_proba(Xte)); bl.update(mode="tfidf_logreg_baseline", seed=0, T=1.0, ece_raw=np.nan, ece_calibrated=np.nan)
    allm = pd.concat([allm, pd.DataFrame([bl])], ignore_index=True)
    allm.to_csv(C.EVAL_DIR / "metrics_all_runs.csv", index=False)

    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr", "specificity_macro"]
    agg = allm.groupby("mode")[keys + ["ece_raw", "ece_calibrated"]].agg(["mean", "std"])
    agg.to_csv(C.EVAL_DIR / "metrics_summary_by_mode.csv")
    primary = allm[(allm["mode"] == "full_fusion") & (allm.seed == C.SEED)].iloc[0]
    prim_df = pd.DataFrame([{k: primary[k] for k in keys}]); prim_df.to_csv(C.OUTPUT_DIR / "metrics.csv", index=False)

    # --- primary model predictions
    d = res[("full_fusion", C.SEED)]
    raw = softmax(d["test_logits"], 1.0); cal = softmax(d["test_logits"], d["T"]); pred = cal.argmax(1)
    out = te[["article_id", "group_id", "language", "headline", "label", "synthetic_type", "source"]].copy()
    out["predicted"] = [C.LABELS[i] for i in pred]; out["correct"] = pred == y
    for i, l in enumerate(C.LABELS):
        out[f"raw_{l}"] = raw[:, i].round(4); out[f"cal_{l}"] = cal[:, i].round(4)
    out["confidence"] = cal.max(1).round(4); out["evidence_available"] = R["ev_mask_test"]
    for i, n in enumerate(["att_semantic", "att_evidence", "att_credibility"]):
        out[n] = d["attention"][:, i].round(4)
    out.to_csv(C.OUTPUT_DIR / "predictions.csv", index=False, encoding="utf-8-sig")

    # --- per language / per class / per synthetic type
    lang_rows = []
    for lg in C.LANGUAGES:
        m = (te.language == lg).values
        mm = metrics(y[m], cal[m]); mm["language"] = lg; lang_rows.append(mm)
    pd.DataFrame(lang_rows).to_csv(C.EVAL_DIR / "metrics_by_language.csv", index=False)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2]); pd.DataFrame(cm, index=C.LABELS, columns=C.LABELS).to_csv(C.EVAL_DIR / "confusion_matrix.csv")
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    pd.DataFrame(dict(class_=C.LABELS, precision=p, recall=r, f1=f, support=s)).to_csv(C.EVAL_DIR / "per_class.csv", index=False)
    stype = out.groupby("synthetic_type")["correct"].agg(["mean", "count"]).reset_index(); stype.to_csv(C.EVAL_DIR / "accuracy_by_synthetic_type.csv", index=False)
    noev = out.groupby("evidence_available")["correct"].agg(["mean", "count"]).reset_index(); noev.to_csv(C.EVAL_DIR / "accuracy_by_evidence_availability.csv", index=False)
    out.groupby("label")[["att_semantic", "att_evidence", "att_credibility"]].mean().to_csv(C.EVAL_DIR / "attention_by_class.csv")

    # =============================== figures
    full = pd.read_csv(C.PROCESSED_DIR / "processed.csv")
    # 1 class distribution
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ct = full.groupby(["split", "label"]).size().unstack()[C.LABELS].loc[["train", "val", "test"]]
    ct.plot(kind="bar", stacked=True, ax=ax[0], color=[PAL[l] for l in C.LABELS], width=0.65, rot=0)
    ax[0].set_title("Class distribution by partition"); ax[0].set_ylabel("records"); ax[0].set_xlabel("")
    ax[0].legend(frameon=False, fontsize=8)
    lt = full.groupby(["language", "label"]).size().unstack()[C.LABELS]
    lt.index = ["English", "Tamil"]; lt.plot(kind="bar", ax=ax[1], color=[PAL[l] for l in C.LABELS], width=0.65, rot=0)
    ax[1].set_title("Class distribution by language"); ax[1].set_xlabel(""); ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(C.EVAL_DIR / "class_distribution.png"); plt.close(fig)
    # 2 confusion matrix
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=C.LABELS, yticklabels=C.LABELS, ax=ax, linewidths=.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test, n=%d)" % len(y)); ax.grid(False)
    fig.savefig(C.EVAL_DIR / "confusion_matrix.png"); plt.close(fig)
    # 3 metrics bar
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    names = ["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)", "ROC-AUC\n(OvR)", "Specificity\n(macro)"]
    vals = [primary[k] * 100 for k in keys]
    b = ax.bar(names, vals, color=BLUE, width=0.6)
    for rect, v in zip(b, vals): ax.text(rect.get_x() + rect.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, 110); ax.set_ylabel("%"); ax.set_title("Prototype test metrics (full fusion, seed %d)" % C.SEED)
    fig.savefig(C.EVAL_DIR / "metrics_bar.png"); plt.close(fig)
    # 4 ROC
    from sklearn.preprocessing import label_binarize
    Y = label_binarize(y, classes=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for i, l in enumerate(C.LABELS):
        fpr, tpr, _ = roc_curve(Y[:, i], cal[:, i]); ax.plot(fpr, tpr, color=PAL[l], label=f"{l} (AUC {roc_auc_score(Y[:, i], cal[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC curves (test)"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(C.EVAL_DIR / "roc_curves.png"); plt.close(fig)
    # 5 confidence distribution raw vs calibrated
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    bins = np.linspace(0.3, 1, 15)
    for a, pr_, t in zip(ax, [raw, cal], [f"Raw softmax (T = 1)", f"Calibrated (T = {d['T']:.2f})"]):
        c = pr_.max(1)
        a.hist(c[pred == y], bins=bins, color=PAL["Authentic"], alpha=.8, label="correct")
        a.hist(c[pred != y], bins=bins, color=PAL["Fabricated"], alpha=.8, label="incorrect")
        a.set_title(t); a.set_xlabel("max class probability"); a.legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("test articles"); fig.savefig(C.EVAL_DIR / "confidence_distribution.png"); plt.close(fig)
    # 6 language comparison
    lang = pd.DataFrame(lang_rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); w = 0.35; xs = np.arange(len(keys))
    for j, (lg, col, nm) in enumerate([("en", BLUE, "English"), ("ta", "#D98E04", "Tamil")]):
        v = lang[lang.language == lg][keys].iloc[0].values * 100
        ax.bar(xs + (j - .5) * w, v, w, color=col, label=f"{nm} (n={int(lang[lang.language==lg].n.iloc[0])})")
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 112); ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Tamil vs English (test partition)"); fig.savefig(C.EVAL_DIR / "language_comparison.png"); plt.close(fig)
    # 7 ablation comparison (mean +- sd over seeds)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    show = ["text_only", "text_evidence", "full_fusion"]; cols = [GREY, "#6C8FC7", BLUE]
    mk = ["accuracy", "f1_macro", "roc_auc_ovr"]; lab = ["Accuracy", "Macro F1", "ROC-AUC"]
    for j, (md, col) in enumerate(zip(show, cols)):
        sub = allm[allm["mode"] == md]
        ax.bar(np.arange(3) + (j - 1) * 0.26, [sub[k].mean() * 100 for k in mk], 0.26,
               yerr=[sub[k].std() * 100 for k in mk], color=col, capsize=3, label=md.replace("_", " + ").replace("text + only", "text only"))
    bl_ = allm[allm["mode"] == "tfidf_logreg_baseline"].iloc[0]
    ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0, 112); ax.set_ylabel("%")
    ax.set_title("Ablation (mean ± sd over %d seeds)" % len(seeds)); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    fig.savefig(C.EVAL_DIR / "ablation_comparison.png"); plt.close(fig)
    # 8 training curves
    h = pd.DataFrame(d["hist"]); fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(h.epoch, h.train_loss, color=BLUE, label="train loss"); ax.plot(h.epoch, h.val_loss, color="#D98E04", label="validation loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("weighted cross-entropy"); ax.legend(frameon=False); ax.set_title("Training curves (full fusion)")
    fig.savefig(C.EVAL_DIR / "training_curves.png"); plt.close(fig)
    # 9 attention by class
    att = out.groupby("label")[["att_semantic", "att_evidence", "att_credibility"]].mean().loc[C.LABELS]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    att.plot(kind="bar", ax=ax, rot=0, color=[BLUE, "#2E7D6B", "#D98E04"], width=0.7)
    ax.set_ylabel("mean attention weight"); ax.set_title("Fusion attention by true class (test)"); ax.legend(["semantic", "evidence", "credibility"], frameon=False, fontsize=8)
    ax.set_xlabel(""); fig.savefig(C.EVAL_DIR / "attention_by_class.png"); plt.close(fig)

    print(agg.round(4).to_string()); print(prim_df.round(4).to_string()); print(pd.DataFrame(lang_rows).round(4).to_string())
    print("baseline", bl)
    print(cm); print(stype); print(noev)


if __name__ == "__main__":
    main()
