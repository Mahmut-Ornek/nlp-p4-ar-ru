"""Export local (gitignored) bilingual human annotation sheets & Round-3 conflict queues.

Why:
  1. Guarantees Shahem (`human_eval_ar.jsonl`) and İbrahim (`human_eval_ru.jsonl`) annotate the
     EXACT same held-out subset and blind A/B order as the LLM judges, without exposing system names.
  2. Collects every item flagged by Round 3 (`flag_for_bilingual_review: true` or blind/ref conflict)
     into one local review queue for bilingual conflict resolution.

Never commit anything written to `outputs/human_sheets/` (it joins raw FLORES text locally).

    python -m src.judge.export_review_queue --item-set flores_devtest --n 50 --annotators shahem ibrahim
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DIRECTIONS, EVALS, ITEM_SETS, PRED, ROOT, SEED, split_direction  # noqa: E402
from src.common.io import index_by_id, read_jsonl, write_jsonl  # noqa: E402
from src.judge.items import build_items, load_predictions, norm_direction  # noqa: E402
from src.judge.reliability import judge_labels, load_judges  # noqa: E402


def export_blind_sheets(item_set: str, directions: list[str], systems: list[str], n: int,
                        seed: int, pred_dir: Path, out_dir: Path, annotators: list[str]):
    preds = load_predictions(pred_dir)
    items = []
    for d in directions:
        items += build_items(item_set, d, systems[0], systems[1], preds, n=n, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Blind worksheet (TSV) — NO system names, NO reference (true blind human eval)
    tsv_path = out_dir / f"blind_worksheet_{item_set}.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "item_set", "direction", "context", "source", "candidate_A", "candidate_B",
                    "verdict (A|B|Tie|Review)", "error_span", "error_type", "severity (minor|major)", "note"])
        for it in items:
            w.writerow([it.id, it.item_set, it.direction, it.context or "", it.source,
                        it.output_A, it.output_B, "", "", "", "", ""])

    # 2. Keyed JSONL templates (system_A/B filled; annotator fills verdict/error_* and removes null/text)
    for ann in annotators:
        rows = [{"id": it.id, "item_set": it.item_set, "direction": it.direction, "annotator": ann,
                 "system_A": it.system_A, "system_B": it.system_B, "verdict": "",
                 "error_span": None, "error_type": None, "severity": None, "note": None}
                for it in items]
        write_jsonl(out_dir / f"template_human_eval_{ann}_{item_set}.jsonl", rows)
    print(f"wrote {len(items)} blind items -> {tsv_path} and {len(annotators)} annotator templates")


def export_round3_conflicts(evals_dir: Path, pred_dir: Path, out_dir: Path):
    judges = load_judges(evals_dir)
    if not judges:
        print(f"no judge_*.jsonl in {evals_dir}, skipping Round-3 conflict queue")
        return
    preds = load_predictions(pred_dir)
    data_cache = {}
    flagged = defaultdict(dict)
    for jname, recs in judges.items():
        for k, r in recs.items():
            if r["round3_with_ref"]["flag_for_bilingual_review"]:
                flagged[k][jname] = r

    queue = []
    for k, by_judge in sorted(flagged.items()):
        item_set, direction, iid, _ = k
        if item_set not in data_cache:
            p = ITEM_SETS.get(item_set)
            data_cache[item_set] = index_by_id(read_jsonl(p)) if p and p.exists() else {}
        d = data_cache[item_set].get(iid, {})
        src_l, tgt_l = split_direction(direction)
        sample_rec = next(iter(by_judge.values()))
        sa, sb = sample_rec["system_A"], sample_rec["system_B"]
        pa = preds.get((item_set, direction, sa), {}).get(iid, {})
        pb = preds.get((item_set, direction, sb), {}).get(iid, {})
        queue.append({
            "id": iid, "item_set": item_set, "direction": direction,
            "system_A": sa, "system_B": sb,
            "source": d.get(src_l), "reference": d.get(tgt_l),
            "output_A": pa.get("prediction"), "output_B": pb.get("prediction"),
            "judges": {jn: {
                "round1": judge_labels(r)["round1"],
                "final": judge_labels(r)["final"],
                "round3": judge_labels(r)["round3"],
                "position_consistent": r["round2_swapped"]["position_consistent"],
                "conflict_with_blind": r["round3_with_ref"]["conflict_with_blind"],
                "evidence": r["round1_blind"]["evidence"],
            } for jn, r in sorted(by_judge.items())},
        })
    q_path = out_dir / "round3_conflicts.jsonl"
    write_jsonl(q_path, queue)
    print(f"wrote {len(queue)} flagged items -> {q_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item-set", default="flores_devtest",
                    choices=["flores_dev", "flores_devtest", "diagnostic", "domain_test"])
    ap.add_argument("--directions", nargs="+", default=DIRECTIONS)
    ap.add_argument("--systems", nargs=2, default=["nllb_direct", "nllb_pivot"])
    ap.add_argument("--n", type=int, default=50, help="items per direction for blind human sheets")
    ap.add_argument("--annotators", nargs="+", default=["shahem", "ibrahim"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pred-dir", type=Path, default=PRED)
    ap.add_argument("--evals-dir", type=Path, default=EVALS)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "human_sheets")
    a = ap.parse_args(argv)

    directions = [norm_direction(d) for d in a.directions]
    export_blind_sheets(a.item_set, directions, a.systems, a.n, a.seed, a.pred_dir, a.out_dir, a.annotators)
    export_round3_conflicts(a.evals_dir, a.pred_dir, a.out_dir)


if __name__ == "__main__":
    main()
