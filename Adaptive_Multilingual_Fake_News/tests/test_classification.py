import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from modules.classification import decide
from modules.confidence_estimation import softmax, fit_temperature
from modules.evidence_consistency import assess
from modules.temporal_assessment import is_eligible
from models.attention_fusion import MaskedAttentionFusion


def test_decide():
    assert decide([0.1, 0.2, 0.7])[0] == "Fabricated"


def test_temperature_sharpens_or_softens():
    lg = np.array([[2.0, 0.0, 0.0]])
    assert softmax(lg, 2.0).max() < softmax(lg, 1.0).max()
    assert abs(softmax(lg, 1.0).sum() - 1) < 1e-9


def test_temporal_cutoff():
    assert is_eligible("2026-01-01", "2026-01-01") and not is_eligible("2026-01-02", "2026-01-01")


def test_insufficient_not_contradiction():
    a = assess("Bridge approved in Salem", "Rainfall bulletin for Madurai", 0.02)
    assert a["label"] == "insufficient"


def test_numeric_mismatch_contradicts():
    a = assess("Bridge worth Rs 90 crore approved in Salem", "Bridge worth Rs 9 crore approved in Salem", 0.8)
    assert a["label"] == "contradiction"


def test_masked_fusion_ignores_missing_source():
    f = MaskedAttentionFusion([4, 3, 2], 8)
    feats = [torch.randn(2, 4), torch.randn(2, 3), torch.randn(2, 2)]
    z, a = f(feats, torch.tensor([[1., 0., 1.], [1., 1., 1.]]))
    assert a[0, 1].item() == 0.0 and abs(a[0].sum().item() - 1) < 1e-5
