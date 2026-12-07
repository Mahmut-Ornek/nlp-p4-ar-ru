"""Project-wide constants. Change things here, never inline in scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:  # pick up HF_TOKEN / API keys from .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA = ROOT / "data"
PRED = ROOT / "outputs" / "predictions"
EVALS = ROOT / "outputs" / "evals"

SEED = 20261207

# Short codes used everywhere in our JSONL files -> FLORES+/NLLB codes
LANGS = {"ar": "arb_Arab", "ru": "rus_Cyrl", "en": "eng_Latn"}
DIRECTIONS = ["ar->ru", "ru->ar"]

# Canonical system names (column `system` in prediction files).
# Ablation variants append a suffix, e.g. "nllb_direct_greedy".
SYSTEMS = ["nllb_direct", "nllb_pivot", "nllb_lora"]

# Item sets = which data file an `id` comes from
ITEM_SETS = {
    "flores_dev": DATA / "flores_dev.jsonl",
    "flores_devtest": DATA / "flores_devtest.jsonl",
    "diagnostic": DATA / "diagnostic_suite.jsonl",
    "domain_dev": DATA / "domain_dev.jsonl",
    "domain_test": DATA / "domain_test.jsonl",
}

DIAGNOSTIC_CATEGORIES = [
    "polarity_flip",
    "role_swap",
    "gender_pivot_trap",
    "script_entity",
    "ambiguity_no_context",
    "ambiguity_with_context",
]

VERDICTS = ["A", "B", "Tie", "Review"]
SEVERITIES = ["minor", "major"]

# Bootstrap settings (auto metrics)
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95


def split_direction(direction: str) -> tuple[str, str]:
    src, tgt = direction.split("->")
    assert src in LANGS and tgt in LANGS, direction
    return src, tgt
