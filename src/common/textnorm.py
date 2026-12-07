"""Normalisation used ONLY for duplicate/leakage detection (never for scoring)."""
import re
import unicodedata

_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF = re.compile(r"[آأإٱ]")  # آ أ إ ٱ -> ا
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)

ARABIC_LETTER = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
CYRILLIC_LETTER = re.compile(r"[Ѐ-ӿ]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


def norm_for_dedup(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _AR_DIACRITICS.sub("", t).replace(_TATWEEL, "")
    t = _ALEF.sub("ا", t).replace("ى", "ي")  # ى -> ي
    t = t.replace("ё", "е")
    t = _NON_WORD.sub(" ", t)
    return " ".join(t.split())


def script_profile(text: str) -> dict[str, float]:
    """Share of Arabic / Cyrillic / Latin letters among all letters."""
    ar = len(ARABIC_LETTER.findall(text))
    cy = len(CYRILLIC_LETTER.findall(text))
    la = len(LATIN_LETTER.findall(text))
    total = ar + cy + la
    if total == 0:
        return {"ar": 0.0, "ru": 0.0, "en": 0.0, "letters": 0}
    return {"ar": ar / total, "ru": cy / total, "en": la / total, "letters": total}
