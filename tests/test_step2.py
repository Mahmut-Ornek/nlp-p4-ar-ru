"""Tests for step 2: markers, diagnostic converter + runner, error-analysis miner."""
import json
from pathlib import Path

import pytest

from scripts.csv_to_diagnostic_jsonl import convert, read_sheet
from src.common.io import read_jsonl, write_jsonl
from src.eval import error_analysis as ea
from src.eval.markers import check, match
from src.eval.run_diagnostics import pair_directions, run

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "diagnostic_authoring_template.tsv"


# ---------------- markers ----------------
def test_marker_matching_rules():
    assert match("الطبيبة", "وصلت والطبيبة إلى المستشفى")          # leading و stripped
    assert not match("الطبيب", "وصلت الطبيبة إلى المستشفى")         # whole token, not substring
    assert match("пришел", "Врач пришёл в больницу.")               # ё -> е
    assert match("в больницу", "Врач пришла в больницу.")           # phrase
    assert match("re:пришл(а|и)", "Врач пришла домой")
    assert check("Автобус не останавливается", ["не"], None)["pass"] is True
    assert check("Автобус останавливается", None, ["не"])["pass"] is True
    assert check("Автобус не останавливается", None, ["не"])["pass"] is False
    assert check("text", None, None)["pass"] is None


# ---------------- converter ----------------
def _sheet(tmp_path, rows, header=None):
    header = header or TEMPLATE.read_text(encoding="utf-8").splitlines()[0]
    p = tmp_path / "s.tsv"
    p.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")
    return read_sheet(p)


def _template_rows():
    return [l for l in TEMPLATE.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]


def test_template_examples_convert_cleanly():
    items, errors, _ = convert(read_sheet(TEMPLATE), include_examples=True)
    assert not errors and len(items) == 8
    assert {i["category"] for i in items} >= {"polarity_flip", "role_swap", "gender_pivot_trap"}
    assert all(i["doc_id"] == i["pair_id"] for i in items)
    items, errors, _ = convert(read_sheet(TEMPLATE))            # EXAMPLE_ rows skipped by default
    assert items == [] and not errors


def test_converter_catches_authoring_errors(tmp_path):
    rows = [r.replace("EXAMPLE_", "p_") for r in _template_rows()]
    # 1) lonely variant
    _, errors, _ = convert(_sheet(tmp_path, rows[:1]))
    assert any("at least 2 variants" in e for e in errors)
    # 2) markers that reject their own reference
    bad = rows[4].replace("пришла\tпришел", "пришел\tпришла")
    _, errors, _ = convert(_sheet(tmp_path, [bad, rows[5]]))
    assert any("fails its ru markers" in e for e in errors)
    # 3) ambiguity pair missing the with_context row
    _, errors, _ = convert(_sheet(tmp_path, [rows[6], rows[0], rows[1]]))
    assert any("ambiguity" in e or "at least 2" in e for e in errors)
    # 4) missing required column
    _, errors, _ = convert(_sheet(tmp_path, ["x\ty"], header="pair_id\tvariant"))
    assert any("missing columns" in e for e in errors)


def test_excel_csv_with_bom(tmp_path):
    header = TEMPLATE.read_text(encoding="utf-8").splitlines()[0].replace("\t", ",")
    rows = ['p1,pos,polarity_flip,الحافلة تتوقف.,Автобус останавливается.,The bus stops.,,,stops,,لا,,не,a,',
            'p1,neg,polarity_flip,الحافلة لا تتوقف.,Автобус не останавливается.,The bus does not stop.,,,not,لا,,не,,a,']
    p = tmp_path / "s.csv"
    p.write_text("﻿" + "\n".join([header] + rows), encoding="utf-8")
    items, errors, _ = convert(read_sheet(p))
    assert not errors and len(items) == 2


# ---------------- runner ----------------
@pytest.fixture
def suite(tmp_path):
    items, errors, _ = convert(read_sheet(TEMPLATE), include_examples=True)
    assert not errors
    # one extra pair WITHOUT markers -> contrastive scoring, both directions
    items += [
        {"id": "c1_a", "item_set": "diagnostic", "doc_id": "c1", "pair_id": "c1", "variant": "a",
         "category": "role_swap", "ar": "ساعد أحمد سارة.", "ru": "Ахмед помог Саре.", "expected": "Ahmed helps"},
        {"id": "c1_b", "item_set": "diagnostic", "doc_id": "c1", "pair_id": "c1", "variant": "b",
         "category": "role_swap", "ar": "ساعدت سارة أحمد.", "ru": "Сара помогла Ахмеду.", "expected": "Sara helps"}]
    p = tmp_path / "diagnostic_suite.jsonl"
    write_jsonl(p, items)
    return p, items


def _preds(tmp_path, items):
    by_pair = {}
    for it in items:
        by_pair.setdefault(it["pair_id"], []).append(it)
    rows = []
    for d in ("ar->ru", "ru->ar"):
        tgt = d.split("->")[1]
        for it in items:
            twin = next(t for t in by_pair[it["pair_id"]] if t is not it)
            for sysname, text, piv in (("nllb_direct", it[tgt], None), ("nllb_pivot", twin[tgt], "x")):
                rows.append({"id": it["id"], "item_set": "diagnostic", "direction": d, "system": sysname,
                             "model": "m", "decoding": "beam4", "prediction": text, "pivot_en": piv, "latency_ms": 1})
    p = tmp_path / "preds.jsonl"
    write_jsonl(p, rows)
    return p


def _judge(id_, d, r1, r3, a="nllb_direct", b="nllb_pivot"):
    return {"id": id_, "item_set": "diagnostic", "direction": d, "judge_model": "jev", "prompt_version": "t",
            "system_A": a, "system_B": b, "round1_blind": {"verdict": r1, "evidence": ""},
            "round2_swapped": {"verdict_mapped_to_orig": r1, "position_consistent": True},
            "round3_with_ref": {"verdict": r3, "conflict_with_blind": r1 != r3, "flag_for_bilingual_review": r1 != r3}}


def test_pair_directions(suite):
    _, items = suite
    amb = [i for i in items if i["pair_id"] == "EXAMPLE_amb01"]
    assert pair_directions(amb) == ["ar->ru"]                       # markers only on the ru side
    assert pair_directions([i for i in items if i["pair_id"] == "c1"]) == ["ar->ru", "ru->ar"]


def test_runner_scores_mt_and_judges(tmp_path, suite):
    suite_path, items = suite
    preds = _preds(tmp_path, items)
    judges = tmp_path / "judge_jev.jsonl"
    write_jsonl(judges, [_judge("EXAMPLE_gen01_fem", "ar->ru", "A", "A"),          # correct
                         _judge("EXAMPLE_gen01_masc", "ar->ru", "B", "A"),         # r1 wrong, r3 right
                         _judge("EXAMPLE_amb01_no_context", "ar->ru", "Review", "A"),
                         _judge("EXAMPLE_amb01_with_context", "ar->ru", "A", "A")])
    s = run(suite_path, [preds], [judges], "nllb_direct", "nllb_pivot", tmp_path)
    mt = s["mt"]["ar->ru"]
    assert mt["nllb_direct"]["gender_script_pivot"]["items"]["rate"] == 1.0
    assert mt["nllb_pivot"]["gender_script_pivot"]["items"]["rate"] == 0.0
    assert mt["nllb_pivot"]["role_swap"]["pairs"]["rate"] == 0.0
    # the contrastive pair was scored with the contrastive method
    rows = read_jsonl(tmp_path / "diagnostics_items.jsonl")
    assert {r["method"] for r in rows if r["pair_id"] == "c1"} == {"contrastive"}
    assert {r["method"] for r in rows if r["id"] == "EXAMPLE_amb01_no_context"} == {"judge_only"}
    assert "ambiguity_review" not in s["mt"]["ru->ar"].get("nllb_direct", {})
    j = s["judges"]["jev"]["ar->ru"]
    # with_context: the mock pivot output equals the shared reference, so both pass -> not a clear case
    assert j["clear_cases"]["n"] == 2 and j["clear_cases"]["r1_acc"] == 0.5
    assert j["ambiguity_with_context"]["r1_decisive_rate"] == 1.0
    assert j["clear_cases"]["r3_acc"] == 1.0
    assert j["ambiguity_no_context"]["r1_review_rate"] == 1.0
    md = (tmp_path / "diagnostics_summary.md").read_text(encoding="utf-8")
    assert "| polarity_flip |" in md and "Judge abstention" in md


def test_runner_without_judges(tmp_path, suite):
    suite_path, items = suite
    s = run(suite_path, [_preds(tmp_path, items)], [], "nllb_direct", "nllb_pivot", tmp_path)
    assert s["judges"] == {} and s["bleu_pick"]["ar->ru"]["clear_n"] > 0


# ---------------- error analysis ----------------
def _seg(id_, d, sysname, chrf, iset="flores_devtest"):
    return {"id": id_, "item_set": iset, "direction": d, "system": sysname, "sent_bleu": chrf, "sent_chrf++": chrf,
            "flags": []}


def _ea_inputs(tmp_path, with_judge=True, with_human=True):
    ev, pr = tmp_path / "evals", tmp_path / "pred"
    ev.mkdir(exist_ok=True)
    pr.mkdir(exist_ok=True)
    segs, preds = [], []
    for i in range(12):
        iid = f"flores_devtest_{i:04d}"
        for sysname, c in (("nllb_direct", 40 + i), ("nllb_pivot", 60 + i)):   # pivot always higher chrF
            segs.append(_seg(iid, "ar->ru", sysname, c))
            preds.append({"id": iid, "item_set": "flores_devtest", "direction": "ar->ru", "system": sysname,
                          "model": "m", "decoding": "beam4", "prediction": f"{sysname} out {i}",
                          "pivot_en": "en" if "pivot" in sysname else None, "latency_ms": 1})
    write_jsonl(ev / "segment_scores.jsonl", segs)
    write_jsonl(pr / "p.jsonl", preds)
    if with_judge:   # judge prefers direct on item 0 although its chrF is lower
        j = _judge("flores_devtest_0000", "ar->ru", "A", "A")
        j["item_set"] = "flores_devtest"
        write_jsonl(ev / "judge_jev.jsonl", [j])
    if with_human:
        write_jsonl(ev / "human_eval_ar.jsonl", [{
            "id": "flores_devtest_0011", "item_set": "flores_devtest", "direction": "ar->ru", "annotator": "shahem",
            "system_A": "nllb_direct", "system_B": "nllb_pivot", "verdict": "A", "error_span": "врач",
            "error_type": "gender_erasure", "severity": "major", "note": "fem lost"}])
    return ev, pr


def test_error_analysis_mines_disagreements(tmp_path):
    ev, pr = _ea_inputs(tmp_path)
    doc = tmp_path / "ea.md"
    c, mode = ea.run(ev, pr, doc, 25, 5, False, "nllb_direct", "nllb_pivot")
    assert mode == "created from template"
    fl = {(r["id"], r["system"]) for r in c["fluent_failures"]}
    gp = {(r["id"], r["system"]) for r in c["good_paraphrases"]}
    assert ("flores_devtest_0000", "nllb_pivot") in fl and ("flores_devtest_0011", "nllb_pivot") in fl
    assert ("flores_devtest_0000", "nllb_direct") in gp
    assert c["error_tables"][0] == {"gender_erasure": {"major": 1}}
    assert any(r["id"] == "flores_devtest_0011" for r in c["pivot_loss"])
    assert json.loads((ev / "error_analysis_candidates.json").read_text(encoding="utf-8"))["metric_disagreements"] == 2


def test_error_analysis_preserves_commentary(tmp_path):
    ev, pr = _ea_inputs(tmp_path)
    doc = tmp_path / "ea.md"
    ea.run(ev, pr, doc, 25, 5, False, "nllb_direct", "nllb_pivot")
    doc.write_text(doc.read_text(encoding="utf-8").replace("_Commentary:_", "_Commentary:_ MY NOTE", 1),
                   encoding="utf-8")
    _, mode = ea.run(ev, pr, doc, 25, 5, True, "nllb_direct", "nllb_pivot")
    text = doc.read_text(encoding="utf-8")
    assert mode == "updated AUTO blocks" and "MY NOTE" in text and text.count("AUTO:BEGIN fluent") == 1


def test_error_analysis_without_judge_or_human(tmp_path):
    ev, pr = _ea_inputs(tmp_path, with_judge=False, with_human=False)
    c, _ = ea.run(ev, pr, tmp_path / "ea.md", 25, 5, False, "nllb_direct", "nllb_pivot")
    assert c["fluent_failures"] == [] and c["error_tables"][0] == {}
    assert "No human annotations" in (tmp_path / "ea.md").read_text(encoding="utf-8")
