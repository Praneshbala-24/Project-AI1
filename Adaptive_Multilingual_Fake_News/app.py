"""Streamlit demo - Adaptive Multilingual Transformer Architecture for Contextual Fake News Verification.
Run:  streamlit run app.py"""
import datetime as dt
import pandas as pd
import streamlit as st
import config as C
from modules.source_credibility import source_names

st.set_page_config(page_title="Fake News Verification", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#16315f,#2f5d9e);color:#fff;padding:18px 24px;border-radius:12px;margin-bottom:14px}
.hero h2{margin:0;font-size:1.45rem}.hero p{margin:4px 0 0;opacity:.88;font-size:.92rem}
.pill{display:inline-block;padding:3px 12px;border-radius:999px;font-weight:600;font-size:.85rem;color:#fff}
.res{border-radius:12px;padding:16px 20px;color:#fff;margin-bottom:8px}
.res h1{margin:0;font-size:2rem;color:#fff}.res span{opacity:.9}
.card{border:1px solid #d9dee8;border-radius:10px;padding:10px 14px;margin-bottom:8px;background:#fafbfd}
.small{font-size:.82rem;color:#5b6577}
.card,.stMarkdown{font-family:'Source Sans Pro','Noto Sans Tamil',sans-serif}
textarea,input{font-family:'Source Sans Pro','Noto Sans Tamil','Noto Sans',sans-serif !important}
</style>""", unsafe_allow_html=True)
COL = {"Authentic": "#2E7D6B", "Misleading": "#D98E04", "Fabricated": "#B5384A"}
VCOL = {"support": "#2E7D6B", "contradiction": "#B5384A", "insufficient": "#7A8394"}


@st.cache_resource(show_spinner="Loading model and evidence index ...")
def load():
    from training.predict import Predictor
    return Predictor()


@st.cache_data
def samples():
    df = pd.read_csv(C.PROCESSED_DIR / "processed.csv")
    te = df[df.split == "test"]
    out = {}
    for lang, ln in [("en", "English"), ("ta", "Tamil")]:
        for lab in C.LABELS:
            r = te[(te.language == lang) & (te.label == lab)].iloc[0]        # first held-out record, no cherry-picking
            out[f"{ln} - {lab}"] = r.to_dict()
    return out


S = samples()
st.markdown('<div class="hero"><h2>Adaptive Multilingual Transformer Architecture for Contextual Fake News Verification</h2>'
            '<p>Tamil + English news &bull; XLM-R-architecture encoder &bull; dynamic evidence retrieval &bull; masked attention fusion '
            '&bull; Authentic / Misleading / Fabricated</p></div>', unsafe_allow_html=True)

tab_an, tab_ev, tab_about = st.tabs(["Analyze news", "Evaluation dashboard", "About this prototype"])

with tab_an:
    with st.sidebar:
        st.header("Demonstration inputs")
        st.caption("Held-out test records of the SYNTHETIC demonstration corpus (first record per language and class).")
        choice = st.selectbox("Load a sample", ["(type your own)"] + list(S), key="sample_choice")
        if st.button("Load sample", use_container_width=True) and choice in S:
            r = S[choice]
            st.session_state.update(headline=r["headline"], body=r["body"], source=r["source"], cutoff=dt.date.fromisoformat(r["pub_date"]))
        st.divider()
        st.markdown("**Model**: compact XLM-RoBERTa-architecture encoder (trained from scratch on the prototype corpus).")
    qp = st.query_params                                   # ?sample=English - Fabricated&auto=1  (used for demos / screenshots)
    if qp.get("sample") in S and not st.session_state.get("_qp_done"):
        r = S[qp["sample"]]
        st.session_state.update(headline=r["headline"], body=r["body"], source=r["source"],
                                cutoff=dt.date.fromisoformat(r["pub_date"]), _qp_done=True, _auto=qp.get("auto") == "1")
    st.session_state.setdefault("headline", ""); st.session_state.setdefault("body", "")
    st.session_state.setdefault("source", "Unknown / not specified"); st.session_state.setdefault("cutoff", dt.date.today())
    c1, c2 = st.columns([3, 1])
    headline = c1.text_input("News headline", key="headline")
    cutoff = c2.date_input("Assessment cutoff date", key="cutoff", help="Evidence published after this date is ignored.")
    body = st.text_area("News article", key="body", height=140)
    src = st.selectbox("Publishing source (auxiliary indicator)", ["Unknown / not specified"] + source_names(), key="source")
    go = st.button("Analyze News", type="primary") or st.session_state.pop("_auto", False)

    if go:
        if not (headline.strip() or body.strip()):
            st.warning("Enter a headline and/or article first.")
        else:
            pred = load()
            r = pred.predict(headline, body, None if src.startswith("Unknown") else src, cutoff.isoformat())
            lang_name = {"ta": "Tamil", "en": "English", "mixed": "Mixed", "unknown": "Unknown"}[r["language"]]
            if r["language"] not in C.LANGUAGES:
                st.warning("Language not recognised as Tamil or English; the model was trained on those two languages only.")
            top = st.columns([2, 1, 1])
            top[0].markdown(f'<div class="res" style="background:{COL[r["label"]]}"><span>Classification result</span>'
                            f'<h1>{r["label"]}</h1><span>Calibrated confidence {r["confidence"]*100:.1f}%</span></div>', unsafe_allow_html=True)
            top[1].metric("Detected language", lang_name)
            top[2].metric("Evidence status", "Retrieved" if r["evidence"]["status"] == "evidence available" else "Not available")

            st.warning("Prototype limitation: this model was trained on synthetic demonstration records, not a sufficiently large collection of independently verified real-world news. Its predicted class and confidence are experimental model outputs, not proof that an article is true or false. Retrieved passages may also be unrelated; review their relevance and publication dates below.")

            a, b = st.columns(2)
            with a:
                st.subheader("Class probability distribution")
                dfp = pd.DataFrame({"Raw softmax": r["raw_probs"], f"Calibrated (T={r['temperature']:.2f})": r["calibrated_probs"]})
                st.bar_chart(dfp.iloc[:, 1], color="#2F5D9E", height=260)
                st.dataframe((dfp * 100).round(1).astype(str) + " %", use_container_width=True)
                st.caption("Raw probabilities are the model's softmax output; calibrated confidence is temperature-scaled on the validation partition.")
            with b:
                st.subheader("Confidence visualisation")
                for lab in C.LABELS:
                    p = r["calibrated_probs"][lab]
                    st.markdown(f"**{lab}** &nbsp; {p*100:.1f}%")
                    st.progress(min(max(p, 0.0), 1.0))
                st.subheader("Fusion attention")
                st.bar_chart(pd.Series(r["attention"]), color="#2E7D6B", height=150)
                st.caption("Masked attention weights; a masked (unavailable) source receives exactly 0. They are not indicators of factual correctness.")

            st.subheader("Evidence consistency")
            st.caption("A retrieved passage is not automatically supporting evidence. Check each claim, passage, relevance score, verdict, and date before drawing a conclusion.")
            v = r["evidence_vector"]
            cc = st.columns(3)
            for col, k in zip(cc, ["support", "contradiction", "insufficient"]):
                col.markdown(f'<div class="card"><span class="pill" style="background:{VCOL[k]}">{k.title()}</span>'
                             f'<h3 style="margin:6px 0 0">{v[k]*100:.1f}%</h3></div>', unsafe_allow_html=True)
            ev = r["evidence"]
            if ev["status"] != "evidence available":
                st.info("Evidence not available: " + ev["note"])
            for it in ev["items"]:
                st.markdown(f'<div class="card"><b>Claim:</b> {it["claim"]}<br><b>Evidence ({it["passage_id"]}, {it["date"]}, {it["source"]}, '
                            f'ref {it["verification_ref"]}):</b> {it["passage"]}<br>'
                            f'<span class="pill" style="background:{VCOL[it["verdict"]]}">{it["verdict"]}</span> '
                            f'<span class="small">relevance {it["relevance"]:.2f}'
                            f'{" &middot; numeric/date mismatch" if it["numeric_mismatch"] else ""}</span></div>', unsafe_allow_html=True)
            if ev["excluded_after_cutoff"]:
                st.warning(f'{len(ev["excluded_after_cutoff"])} retrieved passage(s) were published after the cutoff and were excluded (temporal eligibility).')

            st.subheader("Source credibility indicators")
            sd = r["source"]
            if sd["tier"] == "unknown":
                st.write("No source selected; the credibility stream was masked.")
            else:
                st.dataframe(pd.DataFrame([{k: (round(x, 2) if isinstance(x, float) else x) for k, x in sd.items()}]), hide_index=True, use_container_width=True)
            st.caption("Publisher credibility is an auxiliary feature; it does not prove an article true or false.")
            st.subheader("Final analysis summary")
            st.success(r["summary"])

with tab_ev:
    st.subheader("Evaluation dashboard (prototype, held-out test partition)")
    mpath = C.EVAL_DIR / "metrics_summary_by_mode.csv"
    if not (C.OUTPUT_DIR / "metrics.csv").exists():
        st.info("Run `python run.py` first to produce evaluation outputs.")
    else:
        m = pd.read_csv(C.OUTPUT_DIR / "metrics.csv")
        cols = st.columns(6)
        for c, (k, nm) in zip(cols, [("accuracy", "Accuracy"), ("precision_macro", "Precision"), ("recall_macro", "Recall"),
                                      ("f1_macro", "F1 (macro)"), ("roc_auc_ovr", "ROC-AUC"), ("specificity_macro", "Specificity")]):
            c.metric(nm, f"{m[k].iloc[0]*100:.1f}%")
        st.caption("Synthetic-corpus prototype results; NOT comparable with the paper's reported simulated values.")
        g = st.columns(3)
        for i, f in enumerate(["confusion_matrix", "roc_curves", "metrics_bar", "class_distribution", "confidence_distribution", "language_comparison"]):
            g[i % 3].image(str(C.EVAL_DIR / f"{f}.png"), use_container_width=True)
        st.image(str(C.EVAL_DIR / "ablation_comparison.png"), width=520)

with tab_about:
    st.markdown("""
**What is implemented.** Unicode normalisation, Tamil/English language identification, synthetic misinformation generation,
claim extraction, evidence retrieval from a local time-indexed corpus, temporal eligibility, lexical-numeric evidence consistency,
source-credibility features, masked attention fusion, three-class classification, temperature-scaled confidence and evidence attribution.

**What is not.** The encoder has the XLM-RoBERTa architecture but is small, randomly initialised and character-level (no pretrained
XLM-R weights were available offline). Evidence consistency is a transparent lexical-numeric estimator, not a trained NLI model.
All data are synthetic demonstration records - not real, verified news.
""")
