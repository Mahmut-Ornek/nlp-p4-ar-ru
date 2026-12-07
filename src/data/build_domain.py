"""Build the doc-grouped domain corpus -> data/domain_{train,dev,test}.jsonl.

Sources (pick one with --source):
  tsv    any TSV/TSV.GZ with a document column, e.g. TED2020 (talk id) -- REAL doc ids
  jsonl  any JSONL with doc_id/ar/ru fields                         -- REAL doc ids
  unpc   Helsinki-NLP/un_pc "ar-ru" streamed from the Hub. That release has NO document ids,
         so we use blocks of --block consecutive lines as pseudo-documents (UN files are
         concatenated in document order). This is disclosed in the manifest as
         doc_id_kind = "pseudo_contiguous_block". Prefer tsv/jsonl when real ids exist.

Pipeline: load -> sanity filters -> FLORES leak quarantine -> duplicate grouping
          -> drop exact duplicate pairs -> group-level split -> cross-split verification.

    python -m src.data.build_domain --source unpc --scan 400000 --target 20000
    python -m src.data.build_domain --source tsv --path ted2020.tsv.gz --doc-col talkid --ar-col ar --ru-col ru
"""
import argparse
import csv
import gzip
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA, SEED  # noqa: E402
from src.common.io import iter_jsonl, read_jsonl, write_json, write_jsonl  # noqa: E402
from src.common.textnorm import script_profile  # noqa: E402
from src.data.hygiene import (cross_split_overlap, drop_exact_duplicates,  # noqa: E402
                              flores_leak_filter, group_documents, split_by_group)

MIN_CHARS, MAX_CHARS = 10, 400
MAX_LEN_RATIO = 2.5          # char-length ratio ar/ru outside [1/2.5, 2.5] -> likely misaligned
MIN_SCRIPT_SHARE = 0.8       # ar side must be >=80% Arabic letters, ru side >=80% Cyrillic


# ---------------- loaders ----------------
def load_tsv(path, doc_col, ar_col, ru_col):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r.get(ar_col) and r.get(ru_col):
                yield {"doc_id": f"doc_{r[doc_col]}", "ar": r[ar_col], "ru": r[ru_col]}


def load_jsonl(path):
    for r in iter_jsonl(path):
        yield {"doc_id": str(r["doc_id"]), "ar": r["ar"], "ru": r["ru"]}


def load_unpc(scan, block):
    from datasets import load_dataset
    ds = load_dataset("Helsinki-NLP/un_pc", "ar-ru", split="train", streaming=True)
    for i, r in enumerate(ds):
        if i >= scan:
            break
        t = r["translation"]
        yield {"doc_id": f"unpc_blk{i // block:06d}", "ar": t["ar"], "ru": t["ru"]}


# ---------------- filters ----------------
def sanity_filter(rows):
    kept, dropped = [], {"length": 0, "ratio": 0, "script": 0}
    for r in rows:
        ar, ru = r["ar"].strip(), r["ru"].strip()
        if not (MIN_CHARS <= len(ar) <= MAX_CHARS and MIN_CHARS <= len(ru) <= MAX_CHARS):
            dropped["length"] += 1
            continue
        ratio = len(ar) / len(ru)
        if not (1 / MAX_LEN_RATIO <= ratio <= MAX_LEN_RATIO):
            dropped["ratio"] += 1
            continue
        if script_profile(ar)["ar"] < MIN_SCRIPT_SHARE or script_profile(ru)["ru"] < MIN_SCRIPT_SHARE:
            dropped["script"] += 1
            continue
        kept.append({**r, "ar": ar, "ru": ru})
    return kept, dropped


def sample_whole_docs(rows, target, seed):
    """Down-sample to ~target sentences by keeping WHOLE documents (never cut a doc)."""
    if len(rows) <= target:
        return rows
    docs = {}
    for r in rows:
        docs.setdefault(r["doc_id"], []).append(r)
    order = sorted(docs)
    random.Random(seed).shuffle(order)
    out = []
    for d in order:
        if len(out) >= target:
            break
        out.extend(docs[d])
    return out


def build(rows_iter, source_name, doc_id_kind, target, dev_frac, test_frac, seed, prefix, extra=None):
    raw = list(rows_iter)
    stats = {"source": source_name, "doc_id_kind": doc_id_kind, "seed": seed, **(extra or {}),
             "raw_rows": len(raw), "filters": {}, "thresholds": {
                 "min_chars": MIN_CHARS, "max_chars": MAX_CHARS, "max_len_ratio": MAX_LEN_RATIO,
                 "min_script_share": MIN_SCRIPT_SHARE}}
    rows, stats["filters"]["sanity_dropped"] = sanity_filter(raw)
    rows = sample_whole_docs(rows, target, seed)
    stats["after_sampling"] = len(rows)

    flores = []
    for split in ("dev", "devtest"):
        p = DATA / f"flores_{split}.jsonl"
        if not p.exists():
            raise SystemExit(f"{p} missing: run `python -m src.data.export_flores` first "
                             "(the FLORES leak check is mandatory)")
        flores += read_jsonl(p)
    rows, quarantined = flores_leak_filter(rows, flores)
    stats["flores_quarantined"] = len(quarantined)
    write_jsonl(DATA / "_stats" / "flores_quarantine.jsonl", quarantined)

    doc2group, stats["grouping"] = group_documents(rows)
    rows, stats["exact_duplicate_pairs_dropped"] = drop_exact_duplicates(rows)
    splits = split_by_group(rows, doc2group, dev_frac, test_frac, seed)

    for name, part in splits.items():
        out = []
        for k, r in enumerate(part):
            out.append({"id": f"{prefix}_{name}_{k:06d}", "item_set": f"domain_{name}",
                        "doc_id": r["doc_id"], "ar": r["ar"], "ru": r["ru"], "en_ref": None,
                        "category": "domain"})
        write_jsonl(DATA / f"domain_{name}.jsonl", out)
    stats["splits"] = {n: {"rows": len(p), "documents": len({r["doc_id"] for r in p}),
                           "groups": len({doc2group[r["doc_id"]] for r in p})}
                       for n, p in splits.items()}
    stats["cross_split_overlap"] = cross_split_overlap(splits)
    bad = {k: v for k, v in stats["cross_split_overlap"].items() if any(v.values())}
    stats["leakage_check_passed"] = not bad
    write_json(DATA / "_stats" / "domain.json", stats)
    if bad:
        raise SystemExit(f"LEAKAGE between splits: {bad}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["tsv", "jsonl", "unpc"], required=True)
    ap.add_argument("--path")
    ap.add_argument("--doc-col", default="talkid")
    ap.add_argument("--ar-col", default="ar")
    ap.add_argument("--ru-col", default="ru")
    ap.add_argument("--scan", type=int, default=400_000, help="unpc: rows to stream")
    ap.add_argument("--block", type=int, default=50, help="unpc: lines per pseudo-document")
    ap.add_argument("--target", type=int, default=20_000)
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    if a.source == "tsv":
        it, name, kind, prefix = load_tsv(a.path, a.doc_col, a.ar_col, a.ru_col), Path(a.path).name, "real", "ted"
    elif a.source == "jsonl":
        it, name, kind, prefix = load_jsonl(a.path), Path(a.path).name, "real", "dom"
    else:
        it, name, kind, prefix = (load_unpc(a.scan, a.block), f"Helsinki-NLP/un_pc ar-ru (first {a.scan} rows)",
                                  "pseudo_contiguous_block", "unpc")
    s = build(it, name, kind, a.target, a.dev_frac, a.test_frac, a.seed, prefix,
              extra={"unpc_scan_rows": a.scan, "unpc_block_lines": a.block} if a.source == "unpc" else None)
    print("splits:", s["splits"], "| quarantined:", s["flores_quarantined"],
          "| leakage check passed:", s["leakage_check_passed"])
