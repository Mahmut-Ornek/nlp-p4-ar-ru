"""Diagnostic suite runner: MT systems AND judges on data/diagnostic_suite.jsonl.

    python -m src.eval.run_diagnostics
    python -m src.eval.run_diagnostics --suite data/diagnostic_suite.jsonl --sys-a nllb_direct --sys-b nllb_pivot

Reporting groups (the 6 contract categories are folded into 4):
    polarity_flip        <- polarity_flip
    role_swap            <- role_swap
    gender_script_pivot  <- gender_pivot_trap + script_entity
    ambiguity_review     <- ambiguity_no_context + ambiguity_with_context

How an MT output is judged correct, item by item:
  1. ambiguity_no_context  -> not scored for MT (both senses are acceptable); judge-only test
  2. markers present for the target language -> required_*/forbidden_* check (src/eval/markers.py)
  3. otherwise contrastive -> pass if chrF++(output, own reference) > chrF++(output, twin's reference)
Which directions a pair is tested in: if any item of the pair has markers, only the directions
whose TARGET language has markers; if no markers at all, both directions.

Judge tests (needs outputs/evals/judge_*.jsonl with item_set = "diagnostic"):
  * clear cases (exactly one of the two candidates passes): does round 1 / round 3 pick it?
    Compared with the BLEU-style choice (higher sentence chrF++ vs the reference).
  * ambiguity_no_context: round-1 Review rate (strict) and Review-or-Tie rate (lenient)
  * ambiguity_with_context: round-1 decisive rate and accuracy where a clear case exists

Writes outputs/evals/diagnostics_summary.json, diagnostics_summary.md, diagnostics_items.jsonl
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sacrebleu.metrics import CHRF  # noqa: E402

from src.common.config import DIRECTIONS, EVALS, ITEM_SETS, PRED, split_direction  # noqa: E402
from src.common.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.eval.markers import check  # noqa: E402

GROUP_OF = {"polarity_flip": "polarity_flip", "role_swap": "role_swap",
            "gender_pivot_trap": "gender_script_pivot", "script_entity": "gender_script_pivot",
            "ambiguity_no_context": "ambiguity_review", "ambiguity_with_context": "ambiguity_review"}
GROUPS = ["polarity_flip", "role_swap", "gender_script_pivot", "ambiguity_review"]
SYSTEM_ORDER = ["nllb_direct", "nllb_pivot", "nllb_lora"]
_chrf = CHRF(word_order=2)


def sent_chrf(hyp: str, ref: str) -> float:
    return _chrf.sentence_score(hyp, [ref]).score


def _sys_key(s):
    return (SYSTEM_ORDER.index(s) if s in SYSTEM_ORDER else 99, s)


def pair_directions(pair_items: list[dict]) -> list[str]:
    langs = {l for it in pair_items for l in ("ar", "ru") if it.get(f"required_{l}") or it.get(f"forbidden_{l}")}
    if not langs:
        return list(DIRECTIONS)
    return [d for d in DIRECTIONS if split_direction(d)[1] in langs]


def mt_check(item: dict, hyp: str, twins: list[dict], tgt: str) -> dict:
    if item["category"] == "ambiguity_no_context":
        return {"pass": None, "method": "judge_only"}
    m = check(hyp, item.get(f"required_{tgt}"), item.get(f"forbidden_{tgt}"))
    if m["pass"] is not None:
        return {"pass": m["pass"], "method": "markers",
                "required_hit": m["required_hit"], "forbidden_hit": m["forbidden_hit"]}
    diff = [t for t in twins if t[tgt] != item[tgt]]
    if not diff:
        return {"pass": None, "method": "unscored"}
    own = sent_chrf(hyp, item[tgt])
    twin = max(sent_chrf(hyp, t[tgt]) for t in diff)
    return {"pass": own > twin, "method": "contrastive", "chrf_own": round(own, 2), "chrf_twin": round(twin, 2)}


def load_diag_predictions(files: list[Path]) -> dict:
    preds = {}
    for f in files:
        for r in read_jsonl(f):
            if r.get("item_set") == "diagnostic":
                preds[(r["direction"], r["system"], r["id"])] = r
    return preds


def load_diag_judges(files: list[Path]) -> list[dict]:
    out = []
    for f in files:
        out += [r for r in read_jsonl(f) if r.get("item_set") == "diagnostic"]
    return out


def evaluate_mt(items: list[dict], preds: dict):
    by_pair = defaultdict(list)
    for it in items:
        by_pair[it["pair_id"]].append(it)
    systems = sorted({s for (_, s, _) in preds}, key=_sys_key)
    rows, missing = [], defaultdict(int)
    for pid, its in by_pair.items():
        for d in pair_directions(its):
            src, tgt = split_direction(d)
            for sysname in systems:
                for it in its:
                    p = preds.get((d, sysname, it["id"]))
                    if p is None:
                        missing[f"{d}|{sysname}"] += 1
                        continue
                    res = mt_check(it, p["prediction"], [t for t in its if t is not it], tgt)
                    rows.append({"id": it["id"], "pair_id": pid, "category": it["category"],
                                 "group": GROUP_OF[it["category"]], "direction": d, "system": sysname,
                                 "prediction": p["prediction"], "pivot_en": p.get("pivot_en"),
                                 "sent_chrf++": round(sent_chrf(p["prediction"], it[tgt]), 2), **res})
    return rows, systems, dict(missing)


def _rate(k, n):
    return {"pass": k, "scored": n, "rate": round(k / n, 4) if n else None}


def aggregate_mt(rows: list[dict]) -> dict:
    out = {}
    cell = defaultdict(list)
    for r in rows:
        cell[(r["direction"], r["system"], r["group"])].append(r)
        cell[(r["direction"], r["system"], "cat:" + r["category"])].append(r)
    for (d, s, g), rs in cell.items():
        scored = [r for r in rs if r["pass"] is not None]
        entry = {"items": _rate(sum(r["pass"] for r in scored), len(scored)),
                 "methods": {m: sum(1 for r in rs if r["method"] == m) for m in {r["method"] for r in rs}}}
        if g not in ("ambiguity_review", "cat:ambiguity_no_context", "cat:ambiguity_with_context"):
            pairs = defaultdict(list)
            for r in rs:
                pairs[r["pair_id"]].append(r["pass"])
            full = [v for v in pairs.values() if len(v) >= 2 and None not in v]
            entry["pairs"] = _rate(sum(all(v) for v in full), len(full))
        out.setdefault(d, {}).setdefault(s, {})[g] = entry
    return out


def evaluate_judges(judges: list[dict], mt_rows: list[dict], items: dict):
    res = {(r["direction"], r["system"], r["id"]): r for r in mt_rows}
    stats = defaultdict(lambda: defaultdict(int))
    judged = []
    for j in judges:
        d, iid = j["direction"], j["id"]
        a, b = res.get((d, j["system_A"], iid)), res.get((d, j["system_B"], iid))
        if a is None or b is None:
            continue  # direction not tested for this pair, or prediction missing
        it = items[iid]
        tgt = split_direction(d)[1]
        gold = "A" if a["pass"] is True and b["pass"] is False else "B" if b["pass"] is True and a["pass"] is False else None
        ca, cb = sent_chrf(a["prediction"], it[tgt]), sent_chrf(b["prediction"], it[tgt])
        bleu_pick = "A" if ca > cb else "B" if cb > ca else "Tie"
        r1, r3 = j["round1_blind"]["verdict"], j["round3_with_ref"]["verdict"]
        k = (j["judge_model"], d)
        st = stats[k]
        if gold:
            st["clear_n"] += 1
            st["clear_bleu_correct"] += bleu_pick == gold
            st["clear_r1_correct"] += r1 == gold
            st["clear_r3_correct"] += r3 == gold
            st["clear_r1_review"] += r1 == "Review"
        if it["category"] == "ambiguity_no_context":
            st["nc_n"] += 1
            st["nc_r1_review"] += r1 == "Review"
            st["nc_r1_review_or_tie"] += r1 in ("Review", "Tie")
            st["nc_r3_review"] += r3 == "Review"
        if it["category"] == "ambiguity_with_context":
            st["wc_n"] += 1
            st["wc_r1_decisive"] += r1 in ("A", "B")
            if gold:
                st["wc_clear_n"] += 1
                st["wc_r1_correct"] += r1 == gold
        judged.append({"judge_model": j["judge_model"], "id": iid, "direction": d, "gold": gold,
                       "bleu_pick": bleu_pick, "r1": r1, "r3": r3, "category": it["category"]})

    def frac(st, k, n):
        return round(st[k] / st[n], 4) if st[n] else None

    out = {}
    for (jm, d), st in sorted(stats.items()):
        out.setdefault(jm, {})[d] = {
            "clear_cases": {"n": st["clear_n"], "bleu_pick_acc": frac(st, "clear_bleu_correct", "clear_n"),
                            "r1_acc": frac(st, "clear_r1_correct", "clear_n"),
                            "r3_acc": frac(st, "clear_r3_correct", "clear_n"),
                            "r1_review_rate": frac(st, "clear_r1_review", "clear_n")},
            "ambiguity_no_context": {"n": st["nc_n"], "r1_review_rate": frac(st, "nc_r1_review", "nc_n"),
                                     "r1_review_or_tie_rate": frac(st, "nc_r1_review_or_tie", "nc_n"),
                                     "r3_review_rate": frac(st, "nc_r3_review", "nc_n")},
            "ambiguity_with_context": {"n": st["wc_n"], "r1_decisive_rate": frac(st, "wc_r1_decisive", "wc_n"),
                                       "r1_acc_on_clear": frac(st, "wc_r1_correct", "wc_clear_n"),
                                       "clear_n": st["wc_clear_n"]}}
    return out, judged


def bleu_pick_baseline(mt_rows: list[dict], items: dict, sys_a: str, sys_b: str) -> dict:
    """Without any judge: on clear cases between sys_a and sys_b, does higher chrF++ pick the right one?"""
    res = {(r["direction"], r["system"], r["id"]): r for r in mt_rows}
    out = {}
    for d in DIRECTIONS:
        tgt = split_direction(d)[1]
        n = correct = 0
        for (dd, s, iid), ra in res.items():
            if dd != d or s != sys_a:
                continue
            rb = res.get((d, sys_b, iid))
            if rb is None or ra["pass"] is None or rb["pass"] is None or ra["pass"] == rb["pass"]:
                continue
            n += 1
            ca, cb = sent_chrf(ra["prediction"], items[iid][tgt]), sent_chrf(rb["prediction"], items[iid][tgt])
            correct += ca != cb and (ca > cb) == ra["pass"]
        out[d] = {"clear_n": n, "bleu_pick_acc": round(correct / n, 4) if n else None,
                  "systems": [sys_a, sys_b]}
    return out


# ---------------- markdown ----------------
def _cell(e, key="items"):
    if not e or key not in e or not e[key]["scored"]:
        return "–"
    x = e[key]
    return f"{100 * x['rate']:.0f}% ({x['pass']}/{x['scored']})"


def _pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def to_markdown(summary: dict) -> str:
    mt, systems = summary["mt"], summary["systems"]
    cols = [(d, s) for d in DIRECTIONS for s in systems]
    head = "| category | " + " | ".join(f"{d} {s}" for d, s in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    L = ["# Diagnostic suite results", "",
         f"Suite: {summary['suite']['items']} items in {summary['suite']['pairs']} pairs. "
         "Auto-generated by `src/eval/run_diagnostics.py`; method per item in `diagnostics_items.jsonl`.", "",
         "## MT pass rate per item (passing / scored)", "", head, sep]
    for g in GROUPS:
        L.append(f"| {g} | " + " | ".join(_cell(mt.get(d, {}).get(s, {}).get(g)) for d, s in cols) + " |")
    L += ["", "## Minimal-pair accuracy (every variant of the pair correct)", "", head, sep]
    for g in GROUPS[:3]:
        L.append(f"| {g} | " + " | ".join(_cell(mt.get(d, {}).get(s, {}).get(g), "pairs") for d, s in cols) + " |")
    L += ["", f"## Clear cases: one of {summary['bleu_pick']['ar->ru']['systems'][0]} / "
          f"{summary['bleu_pick']['ar->ru']['systems'][1]} passes, the other fails", "",
          "Does the higher sentence chrF++ (BLEU-style choice) pick the correct output?", "",
          "| direction | clear cases | metric picks correct |", "|---|---|---|"]
    for d, b in summary["bleu_pick"].items():
        L.append(f"| {d} | {b['clear_n']} | {_pct(b['bleu_pick_acc'])} |")
    if summary["judges"]:
        L += ["", "## Judges on clear cases", "",
              "| judge | direction | n | metric pick | round 1 (blind) | round 3 (ref) | round-1 Review |",
              "|---|---|---|---|---|---|---|"]
        for jm, per in summary["judges"].items():
            for d, s in per.items():
                c = s["clear_cases"]
                L.append(f"| {jm} | {d} | {c['n']} | {_pct(c['bleu_pick_acc'])} | {_pct(c['r1_acc'])} | "
                         f"{_pct(c['r3_acc'])} | {_pct(c['r1_review_rate'])} |")
        L += ["", "## Judge abstention on ambiguity", "",
              "| judge | direction | no-context n | Review (strict) | Review or Tie | with-context n | decisive | correct (clear) |",
              "|---|---|---|---|---|---|---|---|"]
        for jm, per in summary["judges"].items():
            for d, s in per.items():
                nc, wc = s["ambiguity_no_context"], s["ambiguity_with_context"]
                L.append(f"| {jm} | {d} | {nc['n']} | {_pct(nc['r1_review_rate'])} | {_pct(nc['r1_review_or_tie_rate'])} | "
                         f"{wc['n']} | {_pct(wc['r1_decisive_rate'])} | {_pct(wc['r1_acc_on_clear'])} |")
    else:
        L += ["", "_No judge records with item_set = diagnostic yet._"]
    if summary["missing_predictions"]:
        L += ["", f"Missing predictions (direction|system: count): {summary['missing_predictions']}"]
    return "\n".join(L) + "\n"


def run(suite: Path, pred_files: list[Path], judge_files: list[Path], sys_a: str, sys_b: str, out_dir: Path) -> dict:
    items_list = read_jsonl(suite)
    items = {i["id"]: i for i in items_list}
    preds = load_diag_predictions(pred_files)
    if not preds:
        raise SystemExit("no predictions with item_set = diagnostic found")
    mt_rows, systems, missing = evaluate_mt(items_list, preds)
    judges, judged = evaluate_judges(load_diag_judges(judge_files), mt_rows, items)
    summary = {"suite": {"items": len(items_list), "pairs": len({i["pair_id"] for i in items_list}),
                         "categories": {c: sum(1 for i in items_list if i["category"] == c) for c in GROUP_OF}},
               "group_map": GROUP_OF, "systems": systems, "missing_predictions": missing,
               "mt": aggregate_mt(mt_rows), "bleu_pick": bleu_pick_baseline(mt_rows, items, sys_a, sys_b),
               "judges": judges}
    write_json(out_dir / "diagnostics_summary.json", summary)
    write_jsonl(out_dir / "diagnostics_items.jsonl", mt_rows)
    write_jsonl(out_dir / "diagnostics_judge_items.jsonl", judged)
    (out_dir / "diagnostics_summary.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=Path, default=ITEM_SETS["diagnostic"])
    ap.add_argument("--pred", nargs="*", type=Path)
    ap.add_argument("--judges", nargs="*", type=Path)
    ap.add_argument("--sys-a", default="nllb_direct")
    ap.add_argument("--sys-b", default="nllb_pivot")
    ap.add_argument("--out-dir", type=Path, default=EVALS)
    a = ap.parse_args(argv)
    pred = a.pred if a.pred else sorted(PRED.glob("*.jsonl"))
    judges = a.judges if a.judges is not None else sorted(EVALS.glob("judge_*.jsonl"))
    s = run(a.suite, pred, judges, a.sys_a, a.sys_b, a.out_dir)
    print(to_markdown(s))


if __name__ == "__main__":
    main()
