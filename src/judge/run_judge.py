"""Run the 3-round judge protocol and write CONTRACTS.md judge records.

Examples (PowerShell: quote the directions or use ar_ru / ru_ar):
    # offline dry-run on mock data (no keys, no cost)
    python -m src.judge.run_judge --judge mock --item-set flores_devtest --n 20 --allow-unfrozen

    # prompt tuning (flores_dev only) + 10-item Jev cost dry-run
    python -m src.judge.run_judge --judge jev --item-set flores_dev --n 10 --pred-dir outputs/judge_dev_candidates
    python -m src.judge.run_judge --judge jev --item-set flores_dev --n 30 --sanity --pred-dir outputs/judge_dev_candidates

    # final runs (needs PROMPT_FROZEN = True in src/judge/prompts.py)
    python -m src.judge.run_judge --judge jev    --item-set flores_devtest --n 200
    python -m src.judge.run_judge --judge jev    --item-set diagnostic
    python -m src.judge.run_judge --judge gemini --item-set flores_devtest --n 200

Where things go
    final runs        outputs/evals/judge_jev.jsonl | judge_council_<key>.jsonl     (committed)
    flores_dev/sanity outputs/evals/tuning/<prompt_version>/...                      (committed, no text)
    raw audit log     outputs/evals/judge_raw/...   (model outputs may quote FLORES -> gitignored)
    run metadata      outputs/evals/run_log_judge.jsonl  (seed, model version, cost; committed)
Re-running the same command resumes: already-judged (id, direction, system pair) rows are skipped.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import EVALS, PRED, SEED  # noqa: E402
from src.common.io import iter_jsonl  # noqa: E402
from src.common.schemas import JudgeRecord  # noqa: E402
from src.judge import prompts  # noqa: E402
from src.judge.items import build_items, load_predictions, norm_direction  # noqa: E402
from src.judge.protocol import run_three_rounds  # noqa: E402
from src.judge.providers import PROVIDER_KEYS, make_provider, output_name  # noqa: E402
from src.judge.providers.base import ProviderError  # noqa: E402

TUNING_SETS = {"flores_dev"}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def _key(r: dict) -> tuple:
    return (r["item_set"], r["direction"], r["id"], tuple(sorted((r["system_A"], r["system_B"]))))


def _append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", required=True, choices=PROVIDER_KEYS)
    ap.add_argument("--model", default=None, help="override the provider's default model id")
    ap.add_argument("--item-set", required=True,
                    choices=["flores_dev", "flores_devtest", "diagnostic", "domain_test", "domain_dev"])
    ap.add_argument("--directions", nargs="+", default=["ar->ru", "ru->ar"])
    ap.add_argument("--systems", nargs=2, default=["nllb_direct", "nllb_pivot"], metavar=("SYS_X", "SYS_Y"))
    ap.add_argument("--n", type=int, default=None, help="items per direction (default: all)")
    ap.add_argument("--pred-dir", type=Path, default=PRED)
    ap.add_argument("--out-dir", type=Path, default=EVALS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--sanity", action="store_true",
                    help="tuning check: compare SYS_X with a truncated copy of itself (judge must pick SYS_X)")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run a non-dev set with an unfrozen prompt (mock dry-runs only!)")
    ap.add_argument("--max-cost", type=float, default=None, help="stop once this many USD are spent")
    ap.add_argument("--budget", type=float, default=4.89, help="total Jev credit, for the sizing printout")
    ap.add_argument("--no-resume", action="store_true", help="overwrite instead of resuming")
    a = ap.parse_args(argv)

    tuning = a.item_set in TUNING_SETS or a.sanity
    if not tuning and not prompts.PROMPT_FROZEN and not a.allow_unfrozen and not a.judge.startswith("mock"):
        raise SystemExit(f"prompt {prompts.PROMPT_VERSION} is not frozen. Tune on flores_dev, then set "
                         f"PROMPT_FROZEN = True in src/judge/prompts.py before judging {a.item_set}.")

    judge = make_provider(a.judge, a.model)
    rel = Path("tuning") / prompts.PROMPT_VERSION if tuning else Path(".")
    fname = output_name(a.judge)
    if a.sanity:
        fname = fname.replace(".jsonl", "_sanity.jsonl")
    elif sorted(a.systems) != ["nllb_direct", "nllb_pivot"]:
        # Keep non-default system pairs in a distinct file so scripts/validate.py sees unique (id, dir, judge)
        pair_tag = "_vs_".join(sorted(a.systems))
        fname = fname.replace(".jsonl", f"_{pair_tag}.jsonl")
    out_path = a.out_dir / rel / fname
    raw_path = a.out_dir / "judge_raw" / rel / fname
    if a.no_resume:
        for p in (out_path, raw_path):
            p.unlink(missing_ok=True)
    done = {_key(r) for r in iter_jsonl(out_path)} if out_path.exists() else set()

    preds = load_predictions(a.pred_dir)
    directions = [norm_direction(d) for d in a.directions]
    items = []
    for d in directions:
        items += build_items(a.item_set, d, a.systems[0], a.systems[1], preds, a.n, a.seed, a.sanity)
    todo = [it for it in items if (it.item_set, it.direction, it.id,
                                   tuple(sorted((it.system_A, it.system_B)))) not in done]
    print(f"[{a.judge}] {a.item_set} {directions} {a.systems}: {len(items)} items, "
          f"{len(items) - len(todo)} already done, {len(todo)} to judge -> {out_path}")

    spent, n_ok, fails, t0 = 0.0, 0, 0, time.time()
    for k, it in enumerate(todo, 1):
        if a.max_cost is not None and spent >= a.max_cost:
            print(f"--max-cost {a.max_cost} reached, stopping (resume later).")
            break
        judge_model = f"{judge.name}:{getattr(judge, 'resolved_model', None) or getattr(judge, 'model', '')}"
        try:
            rec, audit = run_three_rounds(judge, it, prompts.PROMPT_VERSION, judge_model)
        except ProviderError as e:
            fails += 1
            print(f"  ! {it.id} {it.direction}: {e}")
            if e.status in (401, 402, 403, 404, 410) or "missing API key" in str(e) or fails >= 3:
                raise SystemExit("aborting: fix the provider error above, then re-run to resume")
            continue
        fails = 0
        if getattr(judge, "resolved_model", None):  # Jev reports the exact version it used
            rec["judge_model"] = audit["judge_model"] = f"{judge.name}:{judge.resolved_model}"
        JudgeRecord.model_validate(rec)  # never write a row that breaks the contract
        _append(out_path, rec)
        _append(raw_path, audit)
        spent += rec["cost_usd"] or 0.0
        n_ok += 1
        if k % 10 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  spent ${spent:.5f}  ({time.time() - t0:.0f}s)")

    per100 = spent / n_ok * 100 if n_ok else 0.0
    run = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": _git_commit(),
           "judge": a.judge, "judge_model": getattr(judge, "resolved_model", None) or getattr(judge, "model", None),
           "prompt_version": prompts.PROMPT_VERSION, "prompt_frozen": prompts.PROMPT_FROZEN,
           "ab_seed": a.seed, "ab_rule": "src.judge.protocol.ab_assignment(seed,item_set,id,direction)",
           "item_set": a.item_set, "directions": directions, "systems": a.systems, "sanity": a.sanity,
           "n_per_direction": a.n, "n_judged_this_run": n_ok, "output": str(out_path.relative_to(a.out_dir)),
           "cost_usd": round(spent, 6), "cost_per_100_items_usd": round(per100, 6)}
    if n_ok:
        _append(a.out_dir / "run_log_judge.jsonl", run)
    print(f"\ndone: {n_ok} items, ${spent:.5f} total, ${per100:.5f} per 100 three-round items")
    if per100 > 0:
        print(f"budget ${a.budget:.2f} covers ~{int(a.budget / per100 * 100)} three-round items at this rate")


if __name__ == "__main__":
    main()
