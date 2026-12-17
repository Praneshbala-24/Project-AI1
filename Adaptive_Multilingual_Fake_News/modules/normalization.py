"""Module 5.5 - Tamil and English text normalisation."""
import html
import re
import unicodedata

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_ZW = dict.fromkeys([0x200B, 0x200C, 0x200D, 0xFEFF, 0x00AD])   # zero-width / soft hyphen
_TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")


def normalize_text(text: str) -> str:
    """HTML-strip, NFC-normalise, drop zero-width characters, map Tamil digits to ASCII
    and collapse whitespace. Letters, vowel signs and negations are never removed."""
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZW).translate(_TAMIL_DIGITS)
    return _WS.sub(" ", text).strip()
