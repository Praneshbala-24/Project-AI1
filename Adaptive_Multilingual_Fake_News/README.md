# Adaptive Multilingual Transformer Architecture for Contextual Fake News Verification (Phase II prototype)

Executable CPU prototype of the framework in the IEEE paper: Tamil + English news -> normalisation -> language ID ->
transformer encoder -> claim extraction -> time-restricted evidence retrieval -> evidence consistency -> source credibility ->
masked attention fusion -> **Authentic / Misleading / Fabricated** with raw and calibrated probabilities and evidence attribution.

## Honest scope
* All data are **synthetic demonstration records** (template-generated; labelled in `record_origin` / `synthetic_type`). They are not real, verified news.
* Encoder = **XLM-RoBERTa architecture** (`transformers.XLMRobertaModel`), small (~101 k parameters in total), randomly initialised, character-level vocabulary,
  trained from scratch. **Pretrained `xlm-roberta-base` was not used** (no hub access where this was run). Set `ENCODER_MODE = "pretrained"` in `config.py` on a
  machine with internet to use it (the code path exists but was not executed in the reported runs).
* Evidence consistency is a transparent lexical-numeric estimator, not a trained NLI model. Evidence retrieval is char-n-gram TF-IDF within the claim's language.
* The paper's 93.09 % etc. are *simulated* paper values; this prototype's metrics (see `outputs/`) are measured and are not comparable with them.

## Run
```
pip install -r requirements.txt
python run.py                 # dataset -> train (3 ablations x 3 seeds, ~15 min CPU) -> evaluate -> sample predictions
python run.py --skip-train    # reuse artifacts/
python -m training.custom_demo
python -m training.make_screenshots   # needs playwright + chromium
streamlit run app.py
python -m pytest tests
```
Deep links for demos: `http://localhost:8501/?sample=Tamil - Misleading&auto=1`. Tamil text needs a Tamil font (e.g. `fonts-noto-core`).

## Layout
`config.py`, `app.py`, `run.py`; `modules/` (preprocessing, normalization, language_detection, dataset_preparation, templates, synthetic_generation,
claim_extraction, evidence_retrieval, temporal_assessment, evidence_consistency, headline_consistency, source_credibility, classification,
confidence_estimation, evidence_attribution); `models/` (transformer_encoder, attention_fusion, evidence_model, classifier);
`training/` (train, evaluate, predict, custom_demo, make_screenshots); `dataset/`; `outputs/`; `tests/`; `artifacts/` (trained weights).
Outputs: `outputs/metrics.csv`, `predictions.csv`, `sample_predictions.json`, `custom_predictions.json`, `evaluation/*`, `screenshots/*`,
`run1_initial_features/` (first run, before the headline-body coherence feature was added).
