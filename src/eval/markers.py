"""Marker matching for diagnostic checks.

A marker is matched against the NORMALISED prediction (same normalisation as dedup:
lower-case, no Arabic diacritics/tatweel, unified alef, ё->е, punctuation removed):
  * "re:<pattern>"   -> regex search on the normalised text
  * "two words"      -> phrase match on token boundaries
  * "word"           -> whole-token match; for Arabic a single leading و/ف (and/so) is
                        also stripped from text tokens, so "الطبيبة" matches "والطبيبة".
Inflected forms are NOT generated: list them as alternatives ("пришла|вернулась").
"""
import re

from src.common.textnorm import norm_for_dedup

_AR_CONJ = ("و", "ف")


def _tokens(norm_text: str) -> set[str]:
    toks = set(norm_text.split())
    extra = {t[1:] for t in toks if len(t) > 2 and t[0] in _AR_CONJ}
    return toks | extra


def match(marker: str, text: str) -> bool:
    norm = norm_for_dedup(text)
    if marker.startswith("re:"):
        return re.search(marker[3:], norm) is not None
    m = norm_for_dedup(marker)
    if not m:
        return False
    if " " in m:
        return f" {m} " in f" {norm} "
    return m in _tokens(norm)


def check(text: str, required: list[str] | None, forbidden: list[str] | None) -> dict:
    """Return {'pass': bool|None, 'required_hit': [...], 'forbidden_hit': [...]}.
    pass is None when there are no markers at all."""
    if not required and not forbidden:
        return {"pass": None, "required_hit": [], "forbidden_hit": []}
    req_hit = [m for m in (required or []) if match(m, text)]
    forb_hit = [m for m in (forbidden or []) if match(m, text)]
    ok = (bool(req_hit) or not required) and not forb_hit
    return {"pass": ok, "required_hit": req_hit, "forbidden_hit": forb_hit}
