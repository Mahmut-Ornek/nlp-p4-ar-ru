"""Detect degenerate MT outputs (week 12 lecture: Qwen copying Turkish into Dutch, local
LLMs looping because they never emit the end token).

Hard flags  -> the segment counts as a failure (logged in the failure table).
Soft flags  -> reported only.
A SYSTEM whose hard-flag rate exceeds BROKEN_SYSTEM_RATE is marked broken and left out of
the ranking tables ("nonsense, we don't include it"), with the reason shown.

We do NOT drop individual bad segments from a working system's BLEU: that would hide its
failures and inflate its score. Its BLEU is always computed on the full test set.
"""
import re

from src.common.textnorm import norm_for_dedup, script_profile

HARD = ("empty", "wrong_script", "source_copy", "repetition_loop")
SOFT = ("length_outlier",)
BROKEN_SYSTEM_RATE = 0.20
MIN_TARGET_SCRIPT = 0.5
_CHAR_LOOP = re.compile(r"(.{3,20}?)\1{4,}", re.DOTALL)


def _token_loop(tokens: list[str], max_n: int = 4, min_repeats: int = 4) -> bool:
    for n in range(1, max_n + 1):
        for i in range(0, len(tokens) - n * min_repeats + 1):
            gram = tokens[i:i + n]
            if all(tokens[i + k * n:i + (k + 1) * n] == gram for k in range(1, min_repeats)):
                return True
    return False


def flag_segment(hyp: str, src: str, tgt_lang: str, src_lang: str) -> list[str]:
    flags = []
    h = hyp.strip()
    if not h:
        return ["empty"]
    prof = script_profile(h)
    if prof["letters"] and prof[tgt_lang] < MIN_TARGET_SCRIPT:
        flags.append("wrong_script")
    if norm_for_dedup(h) == norm_for_dedup(src) or (prof["letters"] and prof[src_lang] > 0.5):
        flags.append("source_copy")
    toks = h.split()
    if _token_loop(toks) or _CHAR_LOOP.search(h) or (len(toks) >= 12 and len(set(toks)) / len(toks) < 0.25):
        flags.append("repetition_loop")
    ratio = len(h) / max(1, len(src.strip()))
    if ratio > 3.0 or ratio < 0.25:
        flags.append("length_outlier")
    return flags


def system_status(flag_lists: list[list[str]]) -> dict:
    n = len(flag_lists)
    hard = sum(1 for f in flag_lists if any(x in HARD for x in f))
    counts = {k: sum(1 for f in flag_lists if k in f) for k in HARD + SOFT}
    rate = hard / n if n else 0.0
    return {"segments": n, "hard_failures": hard, "hard_failure_rate": round(rate, 4),
            "flag_counts": counts, "broken": rate > BROKEN_SYSTEM_RATE,
            "broken_threshold": BROKEN_SYSTEM_RATE}
