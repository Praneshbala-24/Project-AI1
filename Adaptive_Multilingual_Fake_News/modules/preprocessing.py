"""Module 5.3 - dataset preprocessing: cleaning, duplicate removal, language labelling."""
import hashlib
import pandas as pd
from .normalization import normalize_text
from .language_detection import detect_language


def clean_record(headline: str, body: str):
    return normalize_text(headline), normalize_text(body)


def fingerprint(headline: str, body: str) -> str:
    key = (normalize_text(headline) + "||" + normalize_text(body)).lower()
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def preprocess_dataframe(df: pd.DataFrame):
    """Clean headline/body, add detected language and remove exact duplicates.
    Returns (clean_df, n_removed)."""
    df = df.copy()
    df["headline"] = df["headline"].map(normalize_text)
    df["body"] = df["body"].map(normalize_text)
    df["language_detected"] = (df["headline"] + " " + df["body"]).map(detect_language)
    df["fingerprint"] = [fingerprint(h, b) for h, b in zip(df["headline"], df["body"])]
    before = len(df)
    df = df.drop_duplicates("fingerprint", keep="first").reset_index(drop=True)
    return df, before - len(df)
