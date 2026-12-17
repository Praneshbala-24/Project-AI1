"""Module 5.9 - claim extraction: select check-worthy factual sentences from headline + body."""
import re
from typing import List

_SPLIT = re.compile(r"(?<=[.!?।])\s+")
_DIGIT = re.compile(r"\d")
_REPORT = re.compile(r"\b(announced|said|reported|released|approved|recorded|confirmed|will)\b|"
                     r"அறிவித்த|தெரிவித்த|வெளியிட்ட|பதிவான|வழங்க|கூறின|உறுதிப்படுத்திய|தொடங்கு", re.I)


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SPLIT.split(text or "") if len(s.strip()) > 3]


def extract_claims(headline: str, body: str, max_claims: int = 4) -> List[str]:
    """The headline is always a claim (it is what readers see). Body sentences are scored by
    numeric content, reporting verbs and position; the top ones are returned in document order."""
    sents = split_sentences(body)
    scored = []
    for i, s in enumerate(sents):
        score = 2.0 * bool(_DIGIT.search(s)) + 1.0 * bool(_REPORT.search(s)) + (0.5 if i == 0 else 0.0)
        scored.append((score, i, s))
    keep = sorted(sorted(scored, key=lambda t: (-t[0], t[1]))[: max_claims - 1], key=lambda t: t[1])
    claims = [headline.strip()] if headline and headline.strip() else []
    claims += [s for sc, _, s in keep if sc > 0]
    return claims[:max_claims]
