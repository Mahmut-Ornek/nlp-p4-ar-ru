"""Turn a filled blind worksheet (TSV from Excel/Google Sheets) into human_eval_<lang>.jsonl.

    python -m scripts.worksheet_to_human_jsonl outputs/human_sheets/blind_worksheet_flores_devtest.tsv \
        outputs/human_sheets/template_human_eval_ibrahim_flores_devtest.jsonl \
        --out outputs/evals/human_eval_ru.jsonl

The annotator fills only the last five worksheet columns (verdict, error_span, error_type, severity,
note). system_A / system_B come from the template (the worksheet is blind). Rows are joined on
(id, direction). Nothing is guessed: unfilled rows are reported and left out unless --allow-partial.
"""
import argparse
import csv
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.io import read_jsonl, write_jsonl  # noqa: E402
from src.common.schemas import HumanRecord  # noqa: E402


def _col(row: dict, prefix: str) -> str:
    """Worksheet headers carry hints, e.g. 'verdict (A|B|Tie|Review)'."""
    for k, v in row.items():
        if k and k.strip().lower().startswith(prefix):
            return (v or "").strip()
    return ""


def _norm_verdict(v: str) -> str:
    return {"a": "A", "b": "B", "tie": "Tie", "review": "Review"}.get(v.strip().lower(), v.strip())


def convert(sheet_rows: list[dict], template: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    keyed = {(_col(r, "id"), _col(r, "direction")): r for r in sheet_rows}
    out, errors, missing = [], [], []
    for t in template:
        key = (t["id"], t["direction"])
        s = keyed.get(key)
        if s is None or not _col(s, "verdict"):
            missing.append(f"{key[0]} {key[1]}")
            continue
        verdict = _norm_verdict(_col(s, "verdict"))
        rec = {**t, "verdict": verdict,
               "error_span": _col(s, "error_span") or None,
               "error_type": (_col(s, "error_type").lower() or None),
               "severity": (_col(s, "severity").lower() or None),
               "note": _col(s, "note") or None}
        if verdict == "Tie" and (rec["error_type"] or rec["severity"]):
            errors.append(f"{key}: Tie should leave error_type/severity empty")
        try:
            HumanRecord.model_validate(rec)
        except ValidationError as e:
            errors.append(f"{key}: {e.errors()[0]['msg']} @ {e.errors()[0]['loc']}")
            continue
        out.append(rec)
    return out, errors, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("worksheet", type=Path)
    ap.add_argument("template", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true", help="write even if some rows are unfilled")
    a = ap.parse_args(argv)

    raw = a.worksheet.read_text(encoding="utf-8-sig")
    delim = "\t" if "\t" in raw.split("\n", 1)[0] else ","
    rows = list(csv.DictReader(raw.splitlines(), delimiter=delim))
    out, errors, missing = convert(rows, read_jsonl(a.template))
    for e in errors:
        print("ERROR", e)
    print(f"filled: {len(out)}   unfilled: {len(missing)}   errors: {len(errors)}")
    if missing:
        print("unfilled:", ", ".join(missing[:10]), "..." if len(missing) > 10 else "")
    if errors or (missing and not a.allow_partial):
        print("nothing written")
        return 1
    write_jsonl(a.out, out)
    print(f"wrote {len(out)} records -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
