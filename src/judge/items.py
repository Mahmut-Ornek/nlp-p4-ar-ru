"""Which items get judged, and with what text. Shared by run_judge and make_human_sheet.

* Sources/references always come from data/<item_set>.jsonl (CONTRACTS join rule).
* The evaluation order is ONE seeded permutation per item_set, so the first 50 items (human
  sheet) are a subset of the first 200 (judge slice), and both directions use the same items.
"""
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

from src.common.config import ITEM_SETS, SEED, split_direction
from src.common.io import index_by_id, read_jsonl
from src.judge.protocol import ItemInput, ab_assignment

ITEM_SETS_LOCAL = {**ITEM_SETS, "domain_train": ITEM_SETS["domain_dev"].parent / "domain_train.jsonl"}


def norm_direction(d: str) -> str:
    d = d.replace("_", "->").replace("2", "->")
    if "->" not in d:
        d = d.replace("-", "->")
    split_direction(d)
    return d


def load_predictions(pred_dir: Path) -> dict:
    """-> {(item_set, direction, system): {id: prediction_record}} from every *.jsonl in pred_dir."""
    out = defaultdict(dict)
    for f in sorted(Path(pred_dir).glob("*.jsonl")):
        for r in read_jsonl(f):
            out[(r["item_set"], r["direction"], r["system"])][r["id"]] = r
    return out


def eval_order(item_set: str, ids, seed: int = SEED) -> list[str]:
    ids = sorted(ids)
    random.Random(f"{seed}|order|{item_set}").shuffle(ids)
    return ids


def truncate(text: str) -> str:
    """Sanity-check corruption: keep the first half of the tokens (an omission error)."""
    toks = text.split()
    return " ".join(toks[: max(1, len(toks) // 2)])


def build_items(item_set: str, direction: str, sys_x: str, sys_y: str, preds: dict,
                n: Optional[int] = None, seed: int = SEED, sanity: bool = False) -> list[ItemInput]:
    src, tgt = split_direction(direction)
    data_path = ITEM_SETS_LOCAL[item_set]
    if not data_path.exists():
        raise SystemExit(f"{data_path} missing: regenerate data first (see README)")
    data = index_by_id(read_jsonl(data_path))
    px = preds.get((item_set, direction, sys_x), {})
    py = preds.get((item_set, direction, sys_y), {}) if not sanity else px
    if not px or not py:
        have = sorted({k[2] for k in preds if k[0] == item_set and k[1] == direction})
        raise SystemExit(f"no predictions for {item_set} {direction} {sys_x}/{sys_y}. Found systems: {have}")
    if sanity:
        sys_y = f"{sys_x}_truncated"
    common = (set(px) & set(py)) & set(data)
    order = eval_order(item_set, common, seed)
    if n is not None:
        order = order[:n]
    items = []
    for i in order:
        d = data[i]
        out = {sys_x: px[i]["prediction"],
               sys_y: truncate(px[i]["prediction"]) if sanity else py[i]["prediction"]}
        a, b = ab_assignment(seed, item_set, i, direction, sys_x, sys_y)
        ctx = d.get(f"context_{src}") if d.get("category") == "ambiguity_with_context" else None
        items.append(ItemInput(id=i, item_set=item_set, direction=direction, src_lang=src, tgt_lang=tgt,
                               source=d[src], reference=d[tgt], context=ctx,
                               system_A=a, system_B=b, output_A=out[a], output_B=out[b]))
    return items
