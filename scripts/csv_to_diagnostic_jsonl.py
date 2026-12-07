"""Convert the diagnostic authoring sheet (TSV/CSV exported from Google Sheets or Excel)
into data/diagnostic_suite.jsonl, validated against CONTRACTS.md.

    python -m scripts.csv_to_diagnostic_jsonl docs/diagnostic_authoring_template.tsv
    python -m scripts.csv_to_diagnostic_jsonl my_sheet.csv --out data/diagnostic_suite.jsonl

Rules (errors stop the conversion, warnings don't):
  * one row = one variant; rows sharing pair_id form a minimal pair (>= 2 variants)
  * id = <pair_id>_<variant>, doc_id = pair_id (a pair can never be split)
  * rows whose pair_id starts with EXAMPLE_ are skipped (use --include-examples to keep)
  * marker cells use | between alternatives
  * an ambiguity pair = exactly one ambiguity_no_context + one ambiguity_with_context row
  * other pairs: all rows share one category, and the variants' ar AND ru texts must differ
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import DATA  # noqa: E402
from src.common.io import write_jsonl  # noqa: E402
from src.common.schemas import InputItem  # noqa: E402
from src.eval.markers import check  # noqa: E402

COLUMNS = ["pair_id", "variant", "category", "ar", "ru", "en_gloss", "context_ar", "context_ru",
           "expected", "required_ar", "forbidden_ar", "required_ru", "forbidden_ru", "author", "note"]
REQUIRED_COLUMNS = ["pair_id", "variant", "category", "ar", "ru", "expected"]
MARKER_COLS = ["required_ar", "forbidden_ar", "required_ru", "forbidden_ru"]
_ID_OK = re.compile(r"^[A-Za-z0-9_\-]+$")


def read_sheet(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig")          # utf-8-sig strips Excel's BOM
    delim = "\t" if path.suffix.lower() in (".tsv", ".txt") or raw.split("\n", 1)[0].count("\t") else ","
    rows = list(csv.DictReader(raw.splitlines(), delimiter=delim))
    return [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]


def _markers(cell: str) -> list[str] | None:
    alts = [a.strip() for a in cell.split("|") if a.strip()]
    return alts or None


def convert(rows: list[dict], include_examples: bool = False) -> tuple[list[dict], list[str], list[str]]:
    errors, warnings, items = [], [], []
    if rows:
        missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
        if missing:
            return [], [f"missing columns: {missing}"], []
        unknown = [c for c in rows[0] if c and c not in COLUMNS]
        if unknown:
            warnings.append(f"ignored columns: {unknown}")
    for line, r in enumerate(rows, start=2):                # line 1 = header
        if not any(r.values()):
            continue
        pid, var = r.get("pair_id", ""), r.get("variant", "")
        if pid.startswith("EXAMPLE_") and not include_examples:
            continue
        if not _ID_OK.match(pid) or not _ID_OK.match(var):
            errors.append(f"line {line}: pair_id/variant may only use letters, digits, _ and - ({pid!r}, {var!r})")
            continue
        rec = {"id": f"{pid}_{var}", "item_set": "diagnostic", "doc_id": pid, "pair_id": pid,
               "variant": var, "category": r.get("category"), "ar": r.get("ar"), "ru": r.get("ru"),
               "en_ref": r.get("en_gloss") or None, "expected": r.get("expected") or None,
               "context_ar": r.get("context_ar") or None, "context_ru": r.get("context_ru") or None}
        for c in MARKER_COLS:
            m = _markers(r.get(c, ""))
            if m:
                rec[c] = m
        try:
            items.append(InputItem.model_validate(rec).model_dump(exclude_none=True))
        except ValidationError as e:
            err = e.errors()[0]
            errors.append(f"line {line} ({pid}/{var}): {err['msg']} @ {'.'.join(map(str, err['loc']))}")

    ids = Counter(i["id"] for i in items)
    errors += [f"duplicate id {k} (same pair_id + variant twice)" for k, c in ids.items() if c > 1]
    by_pair = defaultdict(list)
    for it in items:
        by_pair[it["pair_id"]].append(it)
    # markers must accept the item's own reference and should reject its twin's reference
    for pid, its in by_pair.items():
        for it in its:
            for lang in ("ar", "ru"):
                req, forb = it.get(f"required_{lang}"), it.get(f"forbidden_{lang}")
                if not (req or forb):
                    continue
                own = check(it[lang], req, forb)
                if not own["pass"]:
                    errors.append(f"{it['id']}: its own {lang} text fails its {lang} markers "
                                  f"(required hit {own['required_hit']}, forbidden hit {own['forbidden_hit']})")
                for tw in its:
                    if tw is not it and tw[lang] != it[lang] and check(tw[lang], req, forb)["pass"]:
                        warnings.append(f"{it['id']}: {lang} markers also accept twin {tw['id']} "
                                        "-> they cannot tell the variants apart")
    for pid, its in by_pair.items():
        cats = {i["category"] for i in its}
        if len(its) < 2:
            errors.append(f"pair {pid}: needs at least 2 variants, found {len(its)}")
            continue
        if cats & {"ambiguity_no_context", "ambiguity_with_context"}:
            c = Counter(i["category"] for i in its)
            if c != Counter({"ambiguity_no_context": 1, "ambiguity_with_context": 1}):
                errors.append(f"pair {pid}: ambiguity pairs need exactly one no_context and one with_context row")
            elif len({i["ar"] for i in its}) > 1 and len({i["ru"] for i in its}) > 1:
                warnings.append(f"pair {pid}: the ambiguous sentence differs between the two rows")
            if not any(i.get(f"required_{l}") or i.get(f"forbidden_{l}") for i in its for l in ("ar", "ru")):
                warnings.append(f"pair {pid}: ambiguity pair without markers -> only the judge part can be scored")
            continue
        if len(cats) > 1:
            errors.append(f"pair {pid}: mixed categories {sorted(cats)}")
        for lang in ("ar", "ru"):
            texts = [i[lang] for i in its]
            if len(set(texts)) < len(texts):
                errors.append(f"pair {pid}: two variants have identical {lang} text (not a minimal pair)")
            elif len(texts) == 2 and SequenceMatcher(None, *texts).ratio() < 0.5:
                warnings.append(f"pair {pid}: {lang} variants differ a lot (similarity "
                                f"{SequenceMatcher(None, *texts).ratio():.2f}); minimal pairs should change one thing")
        if not any(i.get(c) for i in its for c in MARKER_COLS):
            warnings.append(f"pair {pid}: no markers -> scored by contrastive chrF++ only")
    return items, errors, warnings


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--out", type=Path, default=DATA / "diagnostic_suite.jsonl")
    ap.add_argument("--include-examples", action="store_true")
    a = ap.parse_args(argv)
    items, errors, warnings = convert(read_sheet(a.sheet), a.include_examples)
    if not items and not errors:
        errors.append("no items to write (only EXAMPLE_ rows? add your own pairs)")
    for w in warnings:
        print("WARN ", w)
    if errors:
        for e in errors:
            print("ERROR", e)
        print(f"\n{len(errors)} error(s): nothing written.")
        return 1
    write_jsonl(a.out, items)
    cats = Counter(i["category"] for i in items)
    print(f"wrote {len(items)} items / {len({i['pair_id'] for i in items})} pairs -> {a.out}")
    for c, n in sorted(cats.items()):
        print(f"   {c:24s} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
