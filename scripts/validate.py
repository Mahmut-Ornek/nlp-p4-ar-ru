"""Contract checker. Run before every PR (Mahmut runs it again before merging).

    python -m scripts.validate input      data/flores_devtest.jsonl
    python -m scripts.validate prediction outputs/predictions/*.jsonl
    python -m scripts.validate judge      outputs/evals/judge_jev.jsonl
    python -m scripts.validate human      outputs/evals/human_eval_ar.jsonl

Exit code 1 if anything is wrong, so it can gate CI.
"""
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ITEM_SETS, split_direction  # noqa: E402
from src.common.io import index_by_id, iter_jsonl  # noqa: E402
from src.common.schemas import SCHEMAS  # noqa: E402

_data_cache: dict[str, dict] = {}


def _data(item_set: str) -> dict | None:
    if item_set not in _data_cache:
        p = ITEM_SETS.get(item_set)
        _data_cache[item_set] = index_by_id(list(iter_jsonl(p))) if p and p.exists() else None
    return _data_cache[item_set]


def validate_file(kind: str, path: str) -> list[str]:
    model = SCHEMAS[kind]
    errors, keys = [], Counter()
    for n, row in enumerate(iter_jsonl(path), 1):
        try:
            rec = model.model_validate(row)
        except ValidationError as e:
            errors.append(f"{path}:{n} [{row.get('id')}] {e.errors()[0]['msg']} @ {e.errors()[0]['loc']}")
            continue
        if kind == "input":
            keys[rec.id] += 1
            continue
        keys[(rec.id, rec.direction, getattr(rec, "system", None) or getattr(rec, "judge_model", None)
              or getattr(rec, "annotator", None))] += 1
        data = _data(rec.item_set)
        if data is None:
            continue  # data file not present locally -> skip cross-check
        item = data.get(rec.id)
        if item is None:
            errors.append(f"{path}:{n} id {rec.id} not found in {rec.item_set}")
            continue
        if kind == "prediction":
            src, tgt = split_direction(rec.direction)
            if rec.source is not None and rec.source != item[src]:
                errors.append(f"{path}:{n} [{rec.id}] `source` differs from data/{rec.item_set}")
            if rec.reference is not None and rec.reference != item[tgt]:
                errors.append(f"{path}:{n} [{rec.id}] `reference` differs from data/{rec.item_set}")
    dups = [k for k, c in keys.items() if c > 1]
    if dups:
        errors.append(f"{path}: {len(dups)} duplicate keys, e.g. {dups[0]}")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in SCHEMAS:
        print(__doc__)
        return 2
    kind, files = argv[0], argv[1:]
    bad = 0
    for f in files:
        errs = validate_file(kind, f)
        if errs:
            bad += 1
            print(f"FAIL {f} ({len(errs)} problems)")
            for e in errs[:20]:
                print("   ", e)
        else:
            print(f"OK   {f}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
