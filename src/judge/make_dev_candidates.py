"""Create local candidate pairs on `flores_dev` for prompt tuning & the 10-item Jev budget dry-run.

Use this ONLY when İbrahim's NLLB predictions for `flores_dev` are not available yet.
It writes perturbed versions of the `flores_dev` target text to `outputs/judge_dev_candidates/`
(gitignored, never `outputs/predictions/`) so you can test:
  * Jev API connectivity + exact cost per 100 3-round evaluations
  * Position-swap consistency & sanity accuracy (light corruption vs heavy omission/swap)

    python -m src.judge.make_dev_candidates --n 50
    python -m src.judge.run_judge --judge jev --item-set flores_dev --n 10 \
        --pred-dir outputs/judge_dev_candidates --systems dev_light dev_heavy
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DIRECTIONS, ITEM_SETS, ROOT, SEED, split_direction  # noqa: E402
from src.common.io import read_jsonl, write_jsonl  # noqa: E402
from src.judge.items import eval_order  # noqa: E402


def _perturb(text: str, drop_rate: float, swap_prob: float, rng: random.Random) -> str:
    toks = text.split()
    if len(toks) <= 2:
        return text
    kept = [t for t in toks if rng.random() > drop_rate]
    if not kept:
        kept = toks[:1]
    if rng.random() < swap_prob and len(kept) >= 2:
        i = rng.randrange(len(kept) - 1)
        kept[i], kept[i + 1] = kept[i + 1], kept[i]
    return " ".join(kept)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60, help="number of flores_dev items per direction")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "judge_dev_candidates")
    a = ap.parse_args(argv)

    p = ITEM_SETS["flores_dev"]
    if not p.exists():
        raise SystemExit(f"{p} not found. Run `python -m src.data.export_flores` (or mock data) first.")
    rows = read_jsonl(p)
    by_id = {r["id"]: r for r in rows}
    ids = eval_order("flores_dev", by_id.keys(), a.seed)[: a.n]
    rng = random.Random(f"{a.seed}|dev_candidates")

    for direction in DIRECTIONS:
        _, tgt = split_direction(direction)
        tag = direction.replace("->", "_")
        light_rows, heavy_rows = [], []
        for i in ids:
            ref = by_id[i][tgt]
            base = {"id": i, "item_set": "flores_dev", "direction": direction,
                    "model": "synthetic-dev-perturbation", "decoding": "n/a",
                    "pivot_en": None, "latency_ms": 0.0}
            light_rows.append({**base, "system": "dev_light",
                               "prediction": _perturb(ref, 0.08, 0.15, rng)})
            heavy_rows.append({**base, "system": "dev_heavy",
                               "prediction": _perturb(ref, 0.35, 0.45, rng)})
        write_jsonl(a.out_dir / f"dev_light_{tag}.jsonl", light_rows)
        write_jsonl(a.out_dir / f"dev_heavy_{tag}.jsonl", heavy_rows)
    print(f"wrote {len(ids)} dev candidate pairs per direction to {a.out_dir}")


if __name__ == "__main__":
    main()
