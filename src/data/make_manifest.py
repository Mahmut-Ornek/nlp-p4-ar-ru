"""Collect data/_stats/*.json + file hashes into data/manifest.json (this one IS committed).

    python -m src.data.make_manifest
"""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA, SEED  # noqa: E402
from src.common.io import iter_jsonl, sha256_file, write_json  # noqa: E402

FILES = ["flores_dev.jsonl", "flores_devtest.jsonl", "domain_train.jsonl", "domain_dev.jsonl",
         "domain_test.jsonl", "diagnostic_suite.jsonl"]


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=DATA.parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _pkg(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main():
    stats = {}
    for p in sorted((DATA / "_stats").glob("*.json")):
        stats[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    files = {}
    for f in FILES:
        p = DATA / f
        if p.exists():
            rows = list(iter_jsonl(p))
            files[f] = {"rows": len(rows), "documents": len({r["doc_id"] for r in rows}),
                        "sha256": sha256_file(p)}
    manifest = {
        "project": "COE025 P4 - Arabic <-> Russian MT",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "seed": SEED,
        "language_varieties": {"ar": "Modern Standard Arabic (arb_Arab)",
                               "ru": "Standard Russian (rus_Cyrl)",
                               "en": "English (eng_Latn), pivot reference only"},
        "usage_policy": {
            "flores_dev": "prompt tuning, decoding choices, judge calibration ONLY",
            "flores_devtest": "final held-out test; touched once per final system",
            "domain_train": "LoRA training only", "domain_dev": "LoRA early stopping",
            "domain_test": "in-domain held-out test for the LoRA bonus",
        },
        "files": files,
        "pipeline_stats": stats,
        "environment": {"python": platform.python_version(),
                        **{k: _pkg(k) for k in ("datasets", "sacrebleu", "datasketch", "numpy")}},
    }
    write_json(DATA / "manifest.json", manifest)
    print(json.dumps(files, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
