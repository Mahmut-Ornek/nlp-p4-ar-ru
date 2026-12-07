"""Automatic evaluation for every prediction file -> outputs/evals/.

    python -m src.eval.run_auto_metrics                       # all files in outputs/predictions
    python -m src.eval.run_auto_metrics --tokenizers 13a flores200 --n-bootstrap 1000

Writes
  auto_metrics.json      per (item_set, direction): system scores + 95% CI, signatures,
                         latency, degenerate-output status, all pairwise paired-bootstrap tests
  segment_scores.jsonl   sentence BLEU / chrF++ + degenerate flags per (id, system)
                         -> input for error analysis and BLEU-vs-judge comparisons
  failure_table.md       every hard-flagged segment, human-readable
Sources and references are ALWAYS joined from data/*.jsonl by id (single source of truth).
"""
import argparse
import itertools
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sacrebleu.metrics import BLEU, CHRF  # noqa: E402

from src.common.config import CI_LEVEL, EVALS, ITEM_SETS, N_BOOTSTRAP, PRED, SEED, split_direction  # noqa: E402
from src.common.io import index_by_id, read_jsonl, write_json, write_jsonl  # noqa: E402
from src.eval.degenerate import HARD, flag_segment, system_status  # noqa: E402
from src.eval.metrics import (bootstrap_index, ci, corpus_stats, make_metrics,  # noqa: E402
                              paired_test, resample_scores)

# Order used when choosing which system is "A" (baseline) in a pairwise test
BASELINE_PRIORITY = ["nllb_pivot", "nllb_direct", "nllb_lora"]


def _baseline_order(a: str, b: str) -> tuple[str, str]:
    ra = BASELINE_PRIORITY.index(a) if a in BASELINE_PRIORITY else 99
    rb = BASELINE_PRIORITY.index(b) if b in BASELINE_PRIORITY else 99
    return (a, b) if (ra, a) <= (rb, b) else (b, a)


def load_groups(files: list[Path]) -> dict:
    groups = defaultdict(dict)   # (item_set, direction) -> system -> {id: pred}
    for f in files:
        for r in read_jsonl(f):
            key = (r["item_set"], r["direction"])
            groups[key].setdefault(r["system"], {})
            if r["id"] in groups[key][r["system"]]:
                raise SystemExit(f"duplicate prediction {r['id']} for {r['system']} in {f}")
            groups[key][r["system"]][r["id"]] = r
    return groups


def usable_tokenizers(requested):
    ok, skipped = [], {}
    for tok in requested:
        try:
            BLEU(tokenize=tok).corpus_score(["test"], [["test"]])
            ok.append(tok)
        except Exception as e:  # flores200 needs sentencepiece + a one-time model download
            skipped[tok] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:120]}"
    return ok, skipped


def evaluate_group(item_set, direction, systems, metrics, n_boot, seed):
    data = index_by_id(read_jsonl(ITEM_SETS[item_set]))
    src_l, tgt_l = split_direction(direction)
    common = sorted(set.intersection(*(set(p) for p in systems.values())))
    missing = {s: len(p) - len(common) for s, p in systems.items() if len(p) != len(common)}
    if not common:
        raise SystemExit(f"{item_set} {direction}: systems share no ids")
    srcs = [data[i][src_l] for i in common]
    refs = [data[i][tgt_l] for i in common]

    idx = bootstrap_index(len(common), n_boot, seed)
    out = {"n_segments": len(common), "ids_missing_per_system": missing, "systems": {},
           "pairwise": [], "signatures": {}}
    samples, scores = defaultdict(dict), defaultdict(dict)
    seg_rows, failures = [], []
    sent_bleu, sent_chrf = BLEU(effective_order=True), CHRF(word_order=2)

    for sysname, preds in sorted(systems.items()):
        hyps = [preds[i]["prediction"] for i in common]
        flags = [flag_segment(h, s, tgt_l, src_l) for h, s in zip(hyps, srcs)]
        status = system_status(flags)
        lat = [preds[i]["latency_ms"] for i in common]
        entry = {"status": status,
                 "latency_ms": {"mean": round(statistics.mean(lat), 2),
                                "median": round(statistics.median(lat), 2)},
                 "decoding": sorted({preds[i]["decoding"] for i in common}),
                 "model": sorted({preds[i]["model"] for i in common})}
        for mname, metric in metrics.items():
            st = corpus_stats(metric, hyps, refs)
            rs = resample_scores(metric, st.stats, idx)
            lo, hi = ci(rs, CI_LEVEL)
            entry[mname] = {"score": round(st.score, 2), "ci95": [round(lo, 2), round(hi, 2)]}
            out["signatures"][mname] = st.signature
            samples[mname][sysname], scores[mname][sysname] = rs, st.score
        out["systems"][sysname] = entry

        for i, h, r, s, f in zip(common, hyps, refs, srcs, flags):
            seg_rows.append({"id": i, "item_set": item_set, "direction": direction, "system": sysname,
                             "sent_bleu": round(sent_bleu.sentence_score(h, [r]).score, 2),
                             "sent_chrf++": round(sent_chrf.sentence_score(h, [r]).score, 2),
                             "flags": f})
            if any(x in HARD for x in f):
                failures.append({"item_set": item_set, "direction": direction, "system": sysname,
                                 "id": i, "flags": f, "source": s, "prediction": h, "reference": r})

    ranked = [s for s in systems if not out["systems"][s]["status"]["broken"]]
    out["excluded_broken_systems"] = {s: out["systems"][s]["status"]["hard_failure_rate"]
                                      for s in systems if s not in ranked}
    for a, b in itertools.combinations(sorted(ranked), 2):
        a, b = _baseline_order(a, b)
        for mname in metrics:
            out["pairwise"].append({"A": a, "B": b, "metric": mname,
                                    **paired_test(samples[mname][a], samples[mname][b],
                                                  scores[mname][a], scores[mname][b], CI_LEVEL)})
    return out, seg_rows, failures


def failure_markdown(failures: list[dict]) -> str:
    lines = ["# Degenerate-output failure table", "",
             "Auto-generated by `src/eval/run_auto_metrics.py`. Hard flags: " + ", ".join(HARD), "",
             "| set | dir | system | id | flags | prediction (truncated) |", "|---|---|---|---|---|---|"]
    for f in failures:
        pred = f["prediction"].replace("|", "\\|").replace("\n", " ")[:80]
        lines.append(f"| {f['item_set']} | {f['direction']} | {f['system']} | {f['id']} | "
                     f"{', '.join(f['flags'])} | {pred} |")
    if not failures:
        lines.append("| – | – | – | – | none | – |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--tokenizers", nargs="+", default=["13a", "flores200"])
    ap.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=EVALS)
    a = ap.parse_args()

    files = a.files or sorted(PRED.glob("*.jsonl"))
    if not files:
        raise SystemExit("no prediction files found")
    toks, skipped = usable_tokenizers(a.tokenizers)
    metrics = make_metrics(toks)
    report = {"config": {"n_bootstrap": a.n_bootstrap, "ci_level": CI_LEVEL, "seed": a.seed,
                         "bootstrap": "paired, shared index matrix per group, percentile CI",
                         "p_value": "sacrebleu/Moses paired-bs definition, two-sided",
                         "skipped_tokenizers": skipped,
                         "files": [str(f) for f in files]},
              "results": {}}
    all_segs, all_fail = [], []
    for (item_set, direction), systems in sorted(load_groups(files).items()):
        res, segs, fails = evaluate_group(item_set, direction, systems, metrics, a.n_bootstrap, a.seed)
        report["results"][f"{item_set}|{direction}"] = res
        all_segs += segs
        all_fail += fails
        print(f"\n== {item_set} {direction}  (n={res['n_segments']})")
        for s, e in res["systems"].items():
            mark = "  [BROKEN - excluded]" if e["status"]["broken"] else ""
            print(f"  {s:22s} " + "  ".join(f"{m}={e[m]['score']:.2f} [{e[m]['ci95'][0]:.2f},{e[m]['ci95'][1]:.2f}]"
                                            for m in metrics) + mark)
        for p in res["pairwise"]:
            print(f"  {p['B']} - {p['A']} ({p['metric']}): {p['delta_b_minus_a']:+.2f} "
                  f"CI {p['delta_ci']}  p={p['p_value']}")
    write_json(a.out_dir / "auto_metrics.json", report)
    write_jsonl(a.out_dir / "segment_scores.jsonl", all_segs)
    (a.out_dir / "failure_table.md").write_text(failure_markdown(all_fail), encoding="utf-8")
    if skipped:
        print("\nskipped tokenizers:", skipped)


if __name__ == "__main__":
    main()
