"""Model-free tests for src/models (CI has no torch): routing, naming and contract-B records."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models.nllb import Hop
from src.models.run_inference import build_records, out_path, run_system, source_text, system_name


class FakeTranslator:
    """Tags text with the hop so routing is visible; constant latency per hop."""
    def __init__(self):
        self.calls = []

    def translate(self, texts, src, tgt, decoding="beam4", batch_size=1):
        self.calls.append((src, tgt, decoding))
        return Hop([f"{tgt}<{t}>" for t in texts], [10.0] * len(texts))


ITEMS = [{"id": "flores_devtest_0001", "item_set": "flores_devtest", "ar": "نص", "ru": "текст",
          "category": "general"}]


def test_names_and_paths():
    assert system_name("direct", "beam4") == "nllb_direct"
    assert system_name("pivot", "greedy") == "nllb_pivot_greedy"
    d = Path("out")
    assert out_path(d, "nllb_pivot", "ar->ru", "flores_devtest").name == "nllb_pivot_ar_ru.jsonl"
    assert out_path(d, "nllb_direct", "ru->ar", "domain_test").name == "nllb_direct_ru_ar_domain.jsonl"
    assert out_path(d, "nllb_direct", "ar->ru", "diagnostic").name == "nllb_direct_ar_ru_diag.jsonl"


def test_context_prepended_only_for_ambiguity_with_context():
    it = {"ar": "B", "context_ar": "A", "category": "ambiguity_with_context"}
    assert source_text(it, "ar") == "A B"
    assert source_text({**it, "category": "ambiguity_no_context"}, "ar") == "B"


def test_direct_route_has_no_pivot():
    tr = FakeTranslator()
    preds, lat, piv = run_system(tr, ITEMS, "ar->ru", "direct", "beam4", 16)
    assert tr.calls == [("ar", "ru", "beam4")] and piv is None
    assert preds == ["ru<نص>"] and lat == [10.0]


def test_pivot_route_goes_through_english_and_sums_latency():
    tr = FakeTranslator()
    preds, lat, piv = run_system(tr, ITEMS, "ru->ar", "pivot", "greedy", 16)
    assert tr.calls == [("ru", "en", "greedy"), ("en", "ar", "greedy")]
    assert piv == ["en<текст>"] and preds == ["ar<en<текст>>"] and lat == [20.0]


def test_records_follow_contract_and_omit_flores_text():
    rows = build_records(ITEMS, "ar->ru", "nllb_pivot", "m", "beam4", ["x"], [1.234], ["y"])
    assert rows[0]["pivot_en"] == "y" and rows[0]["latency_ms"] == 1.23
    assert "source" not in rows[0] and "reference" not in rows[0]
    with pytest.raises(ValidationError):  # pivot system without pivot_en
        build_records(ITEMS, "ar->ru", "nllb_pivot", "m", "beam4", ["x"], [1.0], None)


def test_lora_pairs_are_bidirectional_and_batches_cover_each_example_once():
    import random

    from src.models.train_lora import bidirectional_pairs, length_grouped_batches
    rows = [{"ar": "أ", "ru": "а"}, {"ar": "ب", "ru": "б"}, {"ar": " ", "ru": "пусто"}]
    pairs = bidirectional_pairs(rows)
    assert pairs == [("ar", "ru", "أ", "а"), ("ru", "ar", "а", "أ"),
                     ("ar", "ru", "ب", "б"), ("ru", "ar", "б", "ب")]   # blank row dropped
    feats = [([1] * n, [2] * n) for n in range(1, 101)]
    batches = length_grouped_batches(feats, 16, random.Random(0), pool=3)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(100)) and all(len(b) <= 16 for b in batches)
