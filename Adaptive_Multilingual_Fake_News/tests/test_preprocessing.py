import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from modules.normalization import normalize_text
from modules.preprocessing import preprocess_dataframe


def test_html_and_whitespace():
    assert normalize_text("<p>Hello   &amp; welcome</p>\n") == "Hello & welcome"


def test_tamil_digits_and_zero_width():
    assert normalize_text("௧௨ மணி​ நேரம்") == "12 மணி நேரம்"


def test_negation_preserved():
    assert "not" in normalize_text("The bridge is <b>not</b> approved")


def test_duplicate_removal():
    df = pd.DataFrame({"headline": ["A b", "A  b", "C"], "body": ["x", "x", "y"]})
    out, removed = preprocess_dataframe(df)
    assert removed == 1 and len(out) == 2
