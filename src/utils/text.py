"""Shared text normalisation used by extraction, caching, and evaluation."""
import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_name(s: str) -> str:
    """Canonical form for entity names and relation predicates.

    Steps: strip surrounding whitespace, Unicode NFKC normalisation,
    lowercase, collapse internal whitespace runs to a single space.

    Used identically at extraction time (Pydantic validators, GLiNER
    post-processing) and at evaluation time, so that names in the cache,
    in the prediction JSONL, and in the gold annotations are all reduced
    to the same canonical representation before comparison.
    """
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _WHITESPACE_RE.sub(" ", s)
    return s
