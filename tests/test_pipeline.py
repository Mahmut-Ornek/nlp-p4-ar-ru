"""Run with:  python -m pytest -q"""
import random

import numpy as np
import pytest
from pydantic import ValidationError
from sacrebleu.metrics import BLEU
from sacrebleu.significance import PairedTest

from src.common.schemas import InputItem, Prediction
from src.data.hygiene import (cross_split_overlap, drop_exact_duplicates, flores_leak_filter,
                              group_documents, split_by_group)
from src.eval.degenerate import flag_segment, system_status
from src.eval.metrics import bootstrap_index, corpus_stats, paired_test, resample_scores

WORDS = "город правительство студентка врач сегодня завтра решил объявил совет доклад встреча министр".split()


def _corpus(n=300, seed=0):
    rng = random.Random(seed)
    refs = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 14))) for _ in range(n)]

    def noisy(p):
        return [" ".join(t for t in r.split() if rng.random() > p) or r for r in refs]
    return refs, noisy(0.20), noisy(0.21)


# ---------------- metrics ----------------
def test_stats_reproduce_corpus_score():
    refs, a, _ = _corpus()
    m = BLEU()
    st = corpus_stats(m, a, refs)
    assert abs(m._compute_score_from_stats(list(st.stats.sum(0))).score - st.score) < 1e-9


def test_paired_bootstrap_agrees_with_sacrebleu():
    refs, a, b = _corpus()
    m = BLEU()
    sa, sb = corpus_stats(m, a, refs), corpus_stats(m, b, refs)
    idx = bootstrap_index(len(refs), 1000, seed=1)
    ours = paired_test(resample_scores(m, sa.stats, idx), resample_scores(m, sb.stats, idx), sa.score, sb.score)
    _, res = PairedTest([("a", a), ("b", b)], {"BLEU": BLEU()}, [refs], test_type="bs", n_samples=1000)()
    theirs = res["BLEU"][1].p_value
    assert abs(ours["p_value"] - theirs) < 0.08, (ours, theirs)
    assert (ours["p_value"] < 0.05) == (theirs < 0.05)


def test_identical_systems_not_significant():
    refs, a, _ = _corpus()
    m = BLEU()
    s = corpus_stats(m, a, refs)
    idx = bootstrap_index(len(refs), 500, seed=2)
    r = resample_scores(m, s.stats, idx)
    assert paired_test(r, r, s.score, s.score)["p_value"] > 0.5


# ---------------- degenerate detector ----------------
@pytest.mark.parametrize("hyp,src,tgt,srcl,flag", [
    ("", "مرحبا", "ru", "ar", "empty"),
    ("الطالبة ذهبت إلى المدرسة", "الطالبة ذهبت إلى المدرسة", "ru", "ar", "source_copy"),
    ("The student went to school", "الطالبة ذهبت إلى المدرسة", "ru", "ar", "wrong_script"),
    ("и " * 20, "الطالبة ذهبت إلى المدرسة اليوم", "ru", "ar", "repetition_loop"),
])
def test_degenerate_flags(hyp, src, tgt, srcl, flag):
    assert flag in flag_segment(hyp, src, tgt, srcl)


def test_clean_output_not_flagged():
    assert flag_segment("Студентка пошла в школу сегодня.", "ذهبت الطالبة إلى المدرسة اليوم.", "ru", "ar") == []


def test_broken_threshold():
    assert system_status([["empty"]] * 3 + [[]] * 7)["broken"] is True
    assert system_status([["empty"]] * 1 + [[]] * 9)["broken"] is False


# ---------------- hygiene ----------------
def _docs():
    rows = []
    for d in range(60):
        for s in range(5):
            rows.append({"doc_id": f"d{d}", "ar": f"جملة رقم {d} {s} عن الاجتماع والتقرير",
                         "ru": f"предложение номер {d} {s} о встрече и докладе"})
    rows.append({"doc_id": "fwd", "ar": rows[0]["ar"], "ru": rows[0]["ru"]})  # forwarded copy of d0
    return rows


def test_duplicate_docs_end_in_same_split():
    rows = _docs()
    doc2group, stats = group_documents(rows)
    assert doc2group["fwd"] == doc2group["d0"] and stats["cross_doc_links"] >= 1
    rows, dropped = drop_exact_duplicates(rows)
    assert dropped == 1
    splits = split_by_group(rows, doc2group, 0.1, 0.1, seed=3)
    where = {r["doc_id"]: n for n, p in splits.items() for r in p}
    assert "fwd" not in where or where["fwd"] == where["d0"]
    assert all(not any(v.values()) for v in cross_split_overlap(splits).values())


def test_flores_leak_filter_exact_and_near():
    flores = [{"ar": "قرر المجلس عقد الاجتماع غدا في المدينة", "ru": "Совет решил провести встречу завтра в городе"}]
    rows = [{"doc_id": "a", "ar": "قرر المجلس عقد الاجتماع غدا في المدينة", "ru": "x"},            # exact (ar)
            {"doc_id": "b", "ar": "y", "ru": "Совет решил провести встречу завтра в городе!!"},     # exact after norm
            {"doc_id": "c", "ar": "قرر المجلس عقد الاجتماع غدا في المدينة الكبيرة", "ru": "z"},     # near
            {"doc_id": "d", "ar": "موضوع مختلف تماما عن الاقتصاد", "ru": "совсем другая тема"}]
    kept, quarantined = flores_leak_filter(rows, flores)
    assert [r["doc_id"] for r in kept] == ["d"] and len(quarantined) == 3


# ---------------- contracts ----------------
def test_pivot_requires_pivot_en():
    base = dict(id="x", item_set="flores_devtest", direction="ar->ru", model="m", decoding="beam4",
                prediction="p", latency_ms=1.0)
    with pytest.raises(ValidationError):
        Prediction(system="nllb_pivot", pivot_en=None, **base)
    with pytest.raises(ValidationError):
        Prediction(system="nllb_direct", pivot_en="hello", **base)
    Prediction(system="nllb_pivot", pivot_en="hello", **base)


def test_diagnostic_needs_pair_fields():
    with pytest.raises(ValidationError):
        InputItem(id="diag_1a", item_set="diagnostic", doc_id="diag_1", ar="a", ru="b",
                  category="polarity_flip")
