import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.language_detection import detect_language


def test_tamil():
    assert detect_language("மதுரை மாவட்டத்தில் மழை பதிவு") == "ta"


def test_english():
    assert detect_language("Rainfall recorded in Madurai district") == "en"


def test_mixed_and_unknown():
    assert detect_language("மதுரை rain madurai மழை heavy") in ("mixed", "ta", "en")
    assert detect_language("12345 !!!") == "unknown"
