"""Reliability & calibration of the judges -> outputs/evals/kappa_summary.json (+ judge_summary.md).

    python -m src.judge.reliability                      # final runs in outputs/evals/
    python -m src.judge.reliability --tuning v1          # prompt-tuning runs (flores_dev / sanity)

Computes, per (item_set|direction) and overall:
  * position consistency %   (round 1 vs swapped round 2), Review / conflict / flag rates, cost
  * pairwise Cohen's kappa between judges (+ Fleiss' kappa when >= 3 judges) and the items they
    disagree on
  * human-human kappa and human-judge kappa (each judge vs each annotator and vs human consensus)
  * Review-abstention accuracy on diagnostic ambiguity pairs:
        ambiguity_no_context   -> correct if the judge says Review
        ambiguity_with_context -> correct if the judge decides (A / B / Tie)
  * win rates per system (what the slides need), incl. per diagnostic category
All verdicts are mapped from A/B to system names first, so a different A/B order can never
fake (dis)agreement.
"""
import argparse
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import EVALS, ITEM_SETS  # noqa: E402
from src.common.io import index_by_id, read_jsonl, write_json  # noqa: E402
from src.judge.protocol import final_verdict, to_system_label  # noqa: E402

VIEWS = ("round1", "final", "round3")


# --------------------------------------------------------------------------- statistics
def cohen_kappa(a: list, b: list) -> dict:
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return {"n": 0, "kappa": None, "agreement": None}
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    kappa = 1.0 if pe == 1 and po == 1 else (0.0 if pe == 1 else (po - pe) / (1 - pe))
    return {"n": n, "kappa": round(kappa, 4), "agreement": round(po, 4)}


def fleiss_kappa(rows: list[list]) -> dict:
    """rows = one list of labels per item (same number of raters per item)."""
    if not rows:
        return {"n": 0, "kappa": None}
    m = len(rows[0])
    cats = sorted({x for r in rows for x in r})
    n = len(rows)
    p_j = {c: sum(r.count(c) for r in rows) / (n * m) for c in cats}
    p_i = [(sum(r.count(c) ** 2 for c in cats) - m) / (m * (m - 1)) for r in rows]
    pbar, pe = sum(p_i) / n, sum(v * v for v in p_j.values())
    kappa = 1.0 if pe == 1 else (pbar - pe) / (1 - pe)
    return {"n": n, "raters": m, "kappa": round(kappa, 4), "agreement": round(pbar, 4)}


def rate(xs) -> float | None:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


# --------------------------------------------------------------------------- loading
def item_key(r: dict) -> tuple:
    return (r["item_set"], r["direction"], r["id"], tuple(sorted((r["system_A"], r["system_B"]))))


def group_name(key: tuple) -> str:
    return f"{key[0]}|{key[1]}"


def judge_labels(r: dict) -> dict:
    a, b = r["system_A"], r["system_B"]
    return {"round1": to_system_label(r["round1_blind"]["verdict"], a, b),
            "final": to_system_label(final_verdict(r), a, b),
            "round3": to_system_label(r["round3_with_ref"]["verdict"], a, b)}


def load_judges(evals_dir: Path) -> dict[str, dict]:
    """-> {judge_name: {item_key: record}}; judge name = file stem without 'judge_' / 'council_'."""
    out = {}
    for f in sorted(evals_dir.glob("judge_*.jsonl")):
        if f.name == "judge_runs.jsonl":
            continue
        name = f.stem.removeprefix("judge_").removeprefix("council_")
        out[name] = {item_key(r): r for r in read_jsonl(f)}
    return out


def load_humans(evals_dir: Path) -> dict[str, dict]:
    """-> {annotator: {item_key: record}} from human_eval_*.jsonl."""
    out = defaultdict(dict)
    for f in sorted(evals_dir.glob("human_eval_*.jsonl")):
        for r in read_jsonl(f):
            out[r["annotator"]][item_key(r)] = r
    return dict(out)


def human_label(r: dict) -> str:
    return to_system_label(r["verdict"], r["system_A"], r["system_B"])


def diag_categories() -> dict[str, str]:
    p = ITEM_SETS["diagnostic"]
    return {i: r["category"] for i, r in index_by_id(read_jsonl(p)).items()} if p.exists() else {}


# --------------------------------------------------------------------------- sections
def per_judge_stats(judges: dict, cats: dict) -> dict:
    out = {}
    for name, recs in judges.items():
        groups = defaultdict(list)
        for k, r in recs.items():
            groups[group_name(k)].append(r)
            groups["ALL"].append(r)
        entry = {}
        for g, rs in sorted(groups.items()):
            wins = {v: Counter(judge_labels(r)[v] for r in rs) for v in ("final", "round3")}
            row = {
                "n": len(rs),
                "position_consistency": rate(r["round2_swapped"]["position_consistent"] for r in rs),
                "review_rate_round1": rate(r["round1_blind"]["verdict"] == "Review" for r in rs),
                "blind_vs_ref_conflict_rate": rate(r["round3_with_ref"]["conflict_with_blind"] for r in rs),
                "flagged_for_bilingual_review": sum(r["round3_with_ref"]["flag_for_bilingual_review"] for r in rs),
                "parse_errors": sum(r["round1_blind"]["evidence"].startswith("parse_error") for r in rs),
                "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rs), 6),
                "win_counts_final": dict(wins["final"]), "win_counts_round3": dict(wins["round3"]),
                "prompt_versions": sorted({r["prompt_version"] for r in rs}),
                "judge_models": sorted({r["judge_model"] for r in rs}),
            }
            sanity_rs = [r for r in rs if r["system_A"].endswith("_truncated") or r["system_B"].endswith("_truncated")]
            if sanity_rs:
                ok = [judge_labels(r)["final"] == (r["system_B"] if r["system_A"].endswith("_truncated")
                                                   else r["system_A"]) for r in sanity_rs]
                row["sanity_pick_intact_rate"] = rate(ok)
            entry[g] = row
        diag = [r for k, r in recs.items() if k[0] == "diagnostic" and k[2] in cats]
        if diag:
            by_cat = defaultdict(lambda: defaultdict(Counter))
            for r in diag:
                by_cat[cats[r["id"]]][r["direction"]][judge_labels(r)["final"]] += 1
            entry["diagnostic_win_counts_by_category"] = {c: {d: dict(v) for d, v in dd.items()}
                                                          for c, dd in sorted(by_cat.items())}
        out[name] = entry
    return out


def pairwise(a_recs: dict, b_recs: dict, label_a, label_b) -> dict:
    common = sorted(set(a_recs) & set(b_recs))
    res = {}
    for g in ["ALL"] + sorted({group_name(k) for k in common}):
        ks = [k for k in common if g == "ALL" or group_name(k) == g]
        res[g] = {v: cohen_kappa([label_a(a_recs[k], v) for k in ks], [label_b(b_recs[k], v) for k in ks])
                  for v in VIEWS}
    return res, common


def judge_agreement(judges: dict, cats: dict) -> dict:
    out = {"pairwise_cohen": {}, "disagreements": {}}
    jl = lambda r, v: judge_labels(r)[v]  # noqa: E731
    for x, y in itertools.combinations(sorted(judges), 2):
        res, common = pairwise(judges[x], judges[y], jl, jl)
        out["pairwise_cohen"][f"{x}~{y}"] = res
        dis = [k for k in common if jl(judges[x][k], "final") != jl(judges[y][k], "final")]
        out["disagreements"][f"{x}~{y}"] = {
            "n": len(dis),
            "by_group": dict(Counter(group_name(k) for k in dis)),
            "by_diagnostic_category": dict(Counter(cats.get(k[2], "?") for k in dis if k[0] == "diagnostic")),
            "examples": [{"item_set": k[0], "direction": k[1], "id": k[2], x: jl(judges[x][k], "final"),
                          y: jl(judges[y][k], "final")} for k in dis[:15]]}
    if len(judges) >= 3:
        names = sorted(judges)
        common = sorted(set.intersection(*(set(judges[n]) for n in names)))
        out["fleiss_all_judges"] = {"judges": names, **{v: fleiss_kappa([[jl(judges[n][k], v) for n in names]
                                                                         for k in common]) for v in VIEWS}}
    return out


def human_agreement(humans: dict, judges: dict) -> dict:
    out = {"annotators": {h: len(r) for h, r in humans.items()}, "human_human": {}, "human_judge": {}}
    hl = lambda r, v: human_label(r)  # noqa: E731 - humans give one blind verdict
    jl = lambda r, v: judge_labels(r)[v]  # noqa: E731
    for x, y in itertools.combinations(sorted(humans), 2):
        res, _ = pairwise(humans[x], humans[y], hl, hl)
        out["human_human"][f"{x}~{y}"] = {g: v["round1"] for g, v in res.items()}
    # consensus = items where every annotator who labelled it agrees (needs >= 2 labels)
    labels = defaultdict(list)
    for recs in humans.values():
        for k, r in recs.items():
            labels[k].append(r)
    consensus = {k: rs[0] for k, rs in labels.items() if len(rs) >= 2 and len({human_label(r) for r in rs}) == 1}
    targets = dict(humans)
    if consensus:
        targets["human_consensus"] = consensus
    for h, hrecs in sorted(targets.items()):
        for j, jrecs in sorted(judges.items()):
            res, _ = pairwise(hrecs, jrecs, hl, jl)
            out["human_judge"][f"{h}~{j}"] = res
    # human error-type distribution (for the error analysis slide)
    out["human_error_types"] = {h: dict(Counter(r.get("error_type") for r in recs.values() if r.get("error_type")))
                                for h, recs in humans.items()}
    return out


def abstention(judges: dict, cats: dict) -> dict:
    out = {}
    for name, recs in judges.items():
        entry = {}
        for view in ("round1", "final", "round3"):
            rows = defaultdict(list)
            for k, r in recs.items():
                c = cats.get(k[2]) if k[0] == "diagnostic" else None
                if c in ("ambiguity_no_context", "ambiguity_with_context"):
                    said_review = judge_labels(r)[view] == "Review"
                    rows[c].append(said_review if c == "ambiguity_no_context" else not said_review)
            if rows:
                allr = rows["ambiguity_no_context"] + rows["ambiguity_with_context"]
                entry[view] = {"no_context_abstained": rate(rows["ambiguity_no_context"]),
                               "with_context_decided": rate(rows["ambiguity_with_context"]),
                               "abstention_accuracy": rate(allr),
                               "n_no_context": len(rows["ambiguity_no_context"]),
                               "n_with_context": len(rows["ambiguity_with_context"])}
        if entry:
            out[name] = entry
    return out


# --------------------------------------------------------------------------- markdown
def markdown(summary: dict) -> str:
    L = ["# Judge reliability summary", "", "Auto-generated by `src/judge/reliability.py`.", "",
         "| judge | slice | n | pos. consistency | Review (R1) | R1 vs R3 conflict | flagged | cost $ | wins (final) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for j, e in summary["judges"].items():
        for g, a in e.items():
            if not isinstance(a, dict) or "n" not in a:
                continue
            L.append(f"| {j} | {g} | {a.get('n')} | {a.get('position_consistency')} | "
                     f"{a.get('review_rate_round1')} | {a.get('blind_vs_ref_conflict_rate')} | "
                     f"{a.get('flagged_for_bilingual_review')} | {a.get('cost_usd')} | {a.get('win_counts_final')} |")
    if summary["judge_agreement"]["pairwise_cohen"]:
        L += ["", "## Judge vs judge (Cohen's kappa)", "",
              "| pair | slice | n | R1 | final | R3 |", "|---|---|---|---|---|---|"]
        for p, res in summary["judge_agreement"]["pairwise_cohen"].items():
            for g, a in res.items():
                L.append(f"| {p} | {g} | {a['round1']['n']} | {a['round1']['kappa']} | "
                         f"{a['final']['kappa']} | {a['round3']['kappa']} |")
    fl = summary["judge_agreement"].get("fleiss_all_judges")
    if fl:
        L += ["", f"**Council Fleiss' kappa** ({', '.join(fl['judges'])}, n={fl['final']['n']}): "
              f"R1={fl['round1']['kappa']}, final={fl['final']['kappa']}, R3={fl['round3']['kappa']}"]
    if summary["human"]["human_human"] or summary["human"]["human_judge"]:
        L += ["", "## Human vs human / judge (Cohen's kappa)", "",
              "| pair | slice | n | vs R1 | vs final | vs R3 |", "|---|---|---|---|---|---|"]
        for p, res in summary["human"]["human_human"].items():
            for g, a in res.items():
                L.append(f"| {p} | {g} | {a['n']} | {a['kappa']} | – | – |")
        for p, res in summary["human"]["human_judge"].items():
            for g, a in res.items():
                L.append(f"| {p} | {g} | {a['round1']['n']} | {a['round1']['kappa']} | "
                         f"{a['final']['kappa']} | {a['round3']['kappa']} |")
    if summary["abstention"]:
        L += ["", "## Review abstention on ambiguity pairs (final verdict)", "",
              "| judge | no-context abstained | with-context decided | accuracy | n (no/with) |",
              "|---|---|---|---|---|"]
        for j, e in summary["abstention"].items():
            f = e.get("final", {})
            L.append(f"| {j} | {f.get('no_context_abstained')} | {f.get('with_context_decided')} | "
                     f"{f.get('abstention_accuracy')} | {f.get('n_no_context')}/{f.get('n_with_context')} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals-dir", type=Path, default=EVALS)
    ap.add_argument("--tuning", default=None, help="prompt version: analyse outputs/evals/tuning/<v>/ instead")
    a = ap.parse_args(argv)
    jdir = a.evals_dir / "tuning" / a.tuning if a.tuning else a.evals_dir
    judges, humans, cats = load_judges(jdir), load_humans(a.evals_dir), diag_categories()
    if not judges:
        raise SystemExit(f"no judge_*.jsonl files in {jdir}")
    summary = {"source_dir": str(jdir), "verdict_views": {
                   "round1": "blind verdict", "final": "round-1 verdict if position-consistent else Review",
                   "round3": "reference-revealed verdict"},
               "judges": per_judge_stats(judges, cats),
               "judge_agreement": judge_agreement(judges, cats),
               "human": human_agreement(humans, judges),
               "abstention": abstention(judges, cats)}
    out = jdir / "kappa_summary.json"
    write_json(out, summary)
    (jdir / "judge_summary.md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
