"""Export FLORES+ arb_Arab / rus_Cyrl / eng_Latn to data/flores_{dev,devtest}.jsonl.

FLORES+ is GATED on Hugging Face: each person must (1) log in, (2) accept the terms on
https://huggingface.co/datasets/openlanguagedata/flores_plus, (3) `export HF_TOKEN=...`.
The terms forbid re-hosting it where crawlers can reach it -> these files are gitignored.
Everyone regenerates them locally; data/manifest.json stores sha256 so we can check we all
have byte-identical files.

    python -m src.data.export_flores                 # from the Hub
    python -m src.data.export_flores --local-dir X   # from a local snapshot (X/dev/arb_Arab.parquet ...)
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA, LANGS  # noqa: E402
from src.common.io import write_json, write_jsonl  # noqa: E402
from src.common.textnorm import norm_for_dedup  # noqa: E402

HF_ID = "openlanguagedata/flores_plus"
EXPECTED = {"dev": 997, "devtest": 1012}


def _load(config: str, split: str, local_dir: str | None, revision: str | None):
    if local_dir:
        import pandas as pd
        return pd.read_parquet(Path(local_dir) / split / f"{config}.parquet").to_dict("records")
    from datasets import load_dataset
    ds = load_dataset(HF_ID, config, split=split, revision=revision, token=os.environ.get("HF_TOKEN"))
    return list(ds)


def _hub_revision(revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(HF_ID, revision=revision, token=os.environ.get("HF_TOKEN")).sha
    except Exception:
        return None


def export(local_dir: str | None = None, revision: str | None = None) -> dict:
    stats = {"source": HF_ID, "hub_revision": None if local_dir else _hub_revision(revision),
             "configs": {k: v for k, v in LANGS.items()}, "splits": {}}
    norms = {}
    for split in ("dev", "devtest"):
        per_lang = {short: {r["id"]: r for r in _load(cfg, split, local_dir, revision)}
                    for short, cfg in LANGS.items()}
        ids = sorted(per_lang["ar"], key=int)
        assert set(ids) == set(per_lang["ru"]) == set(per_lang["en"]), "id mismatch across languages"
        assert len(ids) == EXPECTED[split], f"{split}: expected {EXPECTED[split]} rows, got {len(ids)}"
        rows, versions = [], set()
        for i in ids:
            ar, ru, en = per_lang["ar"][i], per_lang["ru"][i], per_lang["en"][i]
            versions.update(str(x.get("last_updated")) for x in (ar, ru, en))
            url = en.get("url") or ""
            rows.append({
                # FLORES ids restart at 1 in each split -> prefix the split to keep them unique
                "id": f"flores_{split}_{int(i):04d}",
                "item_set": f"flores_{split}",
                # sentences from the same English source article = one document
                "doc_id": "fdoc_" + hashlib.sha1(url.encode()).hexdigest()[:10],
                "ar": ar["text"], "ru": ru["text"], "en_ref": en["text"],
                "category": "general",
                "topic": en.get("topic"),
            })
        write_jsonl(DATA / f"flores_{split}.jsonl", rows)
        norms[split] = {norm_for_dedup(r[l]) for r in rows for l in ("ar", "ru")}
        stats["splits"][split] = {"rows": len(rows), "documents": len({r["doc_id"] for r in rows}),
                                  "flores_versions_in_rows": sorted(versions)}
    stats["dev_devtest_exact_overlap"] = len(norms["dev"] & norms["devtest"])
    write_json(DATA / "_stats" / "flores.json", stats)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir")
    ap.add_argument("--revision", help="pin a Hub commit sha for exact reproducibility")
    a = ap.parse_args()
    s = export(a.local_dir, a.revision)
    print({k: v for k, v in s["splits"].items()}, "dev/devtest overlap:", s["dev_devtest_exact_overlap"])
