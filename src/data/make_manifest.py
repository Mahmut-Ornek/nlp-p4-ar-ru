"""Collect data/_stats/*.json + file hashes into data/manifest.json (this one IS committed).

    python -m src.data.make_manifest            # (re)generate data/manifest.json
    python -m src.data.make_manifest --check    # verify local files against the committed
                                                # manifest; never writes; exit 1 on any problem
"""
import argparse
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


def generate(data_dir: Path = DATA) -> None:
    stats = {}
    for p in sorted((data_dir / "_stats").glob("*.json")):
        stats[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    files = {}
    for f in FILES:
        p = data_dir / f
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
    write_json(data_dir / "manifest.json", manifest)
    print(json.dumps(files, indent=2, ensure_ascii=False))


def check(data_dir: Path = DATA) -> int:
    """Compare every file listed in the committed manifest with the local copy. Read-only."""
    mpath = data_dir / "manifest.json"
    if not mpath.exists():
        print(f"ERROR: {mpath} not found. Pull it from the repo first; --check never creates it.")
        return 1
    try:
        listed = json.loads(mpath.read_text(encoding="utf-8"))["files"]
    except (json.JSONDecodeError, KeyError) as e:
        print(f"ERROR: {mpath} is not a valid manifest ({type(e).__name__}: {e})")
        return 1
    if not listed:
        print(f"ERROR: {mpath} lists no files to verify.")
        return 1
    bad = 0
    for name, expected in listed.items():
        p = data_dir / name
        if not p.exists():
            print(f"MISSING   {name}")
            bad += 1
            continue
        problems = []
        sha = sha256_file(p)
        if sha != expected.get("sha256"):
            problems.append(f"sha256 {sha[:12]}… != expected {str(expected.get('sha256'))[:12]}…")
        if "rows" in expected:
            with open(p, encoding="utf-8", errors="replace") as fh:   # count, don't parse: a
                rows = sum(1 for line in fh if line.strip())          # corrupt line is a MISMATCH, not a crash
            if rows != expected["rows"]:
                problems.append(f"rows {rows} != expected {expected['rows']}")
        if problems:
            print(f"MISMATCH  {name}: " + "; ".join(problems))
            bad += 1
        else:
            print(f"OK        {name}")
    print(f"\n{len(listed) - bad}/{len(listed)} files match {mpath}" + ("" if not bad else " -> FAILED"))
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify local data files against the committed manifest (read-only)")
    ap.add_argument("--data-dir", type=Path, default=DATA, help=argparse.SUPPRESS)  # for tests
    a = ap.parse_args(argv)
    if a.check:
        return check(a.data_dir)
    generate(a.data_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
