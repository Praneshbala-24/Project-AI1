"""Module 5.17 - evidence attribution: link each claim to the passage that supports / contradicts it."""
from typing import List


def build_report(pairs: List[dict], excluded_late: List[dict], mask: float) -> dict:
    if mask == 0:
        return dict(status="evidence not available",
                    note="No eligible passage was retrieved; no fact-checking verdict is made.",
                    items=[], excluded_after_cutoff=excluded_late)
    items = [dict(claim=p["claim"], verdict=p["label"], relevance=round(p["relevance"], 3),
                  passage_id=p["passage_id"], passage=p["passage"], source=p["source"], date=p["pub_date"],
                  verification_ref=p["verification_ref"], numeric_mismatch=p["numeric_mismatch"],
                  unmatched_terms=p["unmatched"]) for p in pairs]
    return dict(status="evidence available", items=items, excluded_after_cutoff=excluded_late)
