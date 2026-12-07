"""Synthetic stand-in data so the whole pipeline can be dry-run WITHOUT FLORES access.
Sentences are template-generated nonsense; numbers coming out of it mean nothing.

    python -m scripts.make_mock_data --out /tmp/mock
      /tmp/mock/flores_snapshot/{dev,devtest}/{arb_Arab,rus_Cyrl,eng_Latn}.parquet
      /tmp/mock/domain.jsonl            (with planted duplicates + planted FLORES leaks)
      /tmp/mock/predictions/*.jsonl     (direct, pivot, a deliberately broken system, *_diag files)
      /tmp/mock/diagnostic_sheet.tsv    (template examples x5 -> run scripts.csv_to_diagnostic_jsonl)
      /tmp/mock/evals/judge_*.jsonl, human_eval_*.jsonl   (mock judge + human files)
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.csv_to_diagnostic_jsonl import convert, read_sheet  # noqa: E402
from src.common.io import write_jsonl  # noqa: E402

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "diagnostic_authoring_template.tsv"
ERROR_TYPES = ["gender_erasure", "entity_drift", "mistranslation", "omission", "fluency", "polarity", "role_swap"]

AR_W = "المدينة الحكومة الطالبة الطبيب الأمم المتحدة اليوم غدا قرر أعلن المجلس التقرير الاجتماع الوزير السلام الاقتصاد المدرسة الحافلة المتحف اللوحة".split()
RU_W = "город правительство студентка врач ООН сегодня завтра решил объявил совет доклад встреча министр мир экономика школа автобус музей картина".split()
EN_W = "city government student doctor UN today tomorrow decided announced council report meeting minister peace economy school bus museum painting".split()


def sent(rng, words, n):
    return " ".join(rng.choice(words) for _ in range(n)) + "."


def flores_snapshot(out: Path, rng):
    texts = {}
    for split, n in (("dev", 997), ("devtest", 1012)):
        rows = {c: [] for c in ("arb_Arab", "rus_Cyrl", "eng_Latn")}
        for i in range(1, n + 1):
            k = rng.randint(6, 14)
            seed = rng.random()
            url = f"https://en.wikinews.org/wiki/mock_{split}_{(i - 1) // 3}"
            for code, words in (("arb_Arab", AR_W), ("rus_Cyrl", RU_W), ("eng_Latn", EN_W)):
                r2 = random.Random(f"{seed}{code}")
                rows[code].append({"id": i, "text": sent(r2, words, k) + f" {1 if split == 'dev' else 2}{i:04d}", "url": url,
                                   "domain": "wikinews", "topic": "mock", "last_updated": "mock"})
        for code, r in rows.items():
            p = out / "flores_snapshot" / split / f"{code}.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(r).to_parquet(p)
        texts[split] = rows
    return texts


def domain(out: Path, rng, flores):
    rows = []
    for d in range(400):
        for s in range(rng.randint(3, 12)):
            k = rng.randint(6, 16)
            rows.append({"doc_id": f"doc{d:04d}", "ar": sent(rng, AR_W, k) + f" {d}-{s}",
                         "ru": sent(rng, RU_W, k) + f" {d}-{s}"})
    # planted exact duplicate across documents (forwarded copy)
    for j in range(30):
        src = rng.choice(rows)
        rows.append({"doc_id": f"fwd{j:03d}", "ar": src["ar"], "ru": src["ru"]})
    # planted near-duplicate (one extra word)
    for j in range(30):
        src = rng.choice(rows)
        rows.append({"doc_id": f"near{j:03d}", "ar": src["ar"].replace(".", " جدا."),
                     "ru": src["ru"].replace(".", " очень.")})
    # planted FLORES devtest leaks
    for j in range(15):
        i = rng.randrange(1012)
        rows.append({"doc_id": f"leak{j:03d}", "ar": flores["devtest"]["arb_Arab"][i]["text"],
                     "ru": flores["devtest"]["rus_Cyrl"][i]["text"]})
    rng.shuffle(rows)
    write_jsonl(out / "domain.jsonl", rows)


def corrupt(rng, text, p):
    toks = text.split()
    toks = [t for t in toks if rng.random() > p] or toks[:1]
    if rng.random() < p and len(toks) > 2:
        i = rng.randrange(len(toks) - 1)
        toks[i], toks[i + 1] = toks[i + 1], toks[i]
    return " ".join(toks)


def predictions(out: Path, rng, flores):
    model = "facebook/nllb-200-distilled-600M"
    for direction, (src_c, tgt_c) in {"ar->ru": ("arb_Arab", "rus_Cyrl"),
                                       "ru->ar": ("rus_Cyrl", "arb_Arab")}.items():
        tag = direction.replace("->", "_")
        rows = {"nllb_direct": [], "nllb_pivot": [], "broken_llm": []}
        for i in range(1012):
            fid = f"flores_devtest_{i + 1:04d}"
            src, ref = flores["devtest"][src_c][i]["text"], flores["devtest"][tgt_c][i]["text"]
            en = flores["devtest"]["eng_Latn"][i]["text"]
            base = {"id": fid, "item_set": "flores_devtest", "direction": direction, "model": model,
                    "decoding": "beam4"}
            rows["nllb_direct"].append({**base, "system": "nllb_direct", "prediction": corrupt(rng, ref, 0.15),
                                        "pivot_en": None, "latency_ms": rng.uniform(80, 160)})
            rows["nllb_pivot"].append({**base, "system": "nllb_pivot", "prediction": corrupt(rng, ref, 0.25),
                                       "pivot_en": en, "latency_ms": rng.uniform(170, 320)})
            pred = src if rng.random() < 0.6 else ("и " * 30).strip() if rng.random() < 0.5 else corrupt(rng, ref, 0.5)
            rows["broken_llm"].append({**base, "system": "broken_llm", "model": "tiny-local-llm",
                                       "decoding": "greedy", "prediction": pred, "pivot_en": None,
                                       "latency_ms": rng.uniform(300, 900)})
        for s, r in rows.items():
            write_jsonl(out / "predictions" / f"{s}_{tag}.jsonl", r)


def diagnostic_sheet(out: Path, copies: int = 5) -> list[dict]:
    lines = TEMPLATE.read_text(encoding="utf-8").splitlines()
    header, body = lines[0], [l for l in lines[1:] if l.startswith("EXAMPLE_")]
    rows = [header] + [l.replace("EXAMPLE_", f"mock{c}_", 1) for c in range(copies) for l in body]
    (out / "diagnostic_sheet.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    items, errors, _ = convert(read_sheet(out / "diagnostic_sheet.tsv"))
    assert not errors, errors
    return items


def diag_predictions(out: Path, rng, items):
    by_pair = {}
    for it in items:
        by_pair.setdefault(it["pair_id"], []).append(it)
    wrong_sense = {"ru": "Мы издалека увидели глаз.", "ar": "رأينا العين من بعيد."}
    for direction in ("ar->ru", "ru->ar"):
        src, tgt = direction.split("->")
        rows = {"nllb_direct": [], "nllb_pivot": []}
        for it in items:
            twin = next(t for t in by_pair[it["pair_id"]] if t is not it)
            base = {"id": it["id"], "item_set": "diagnostic", "direction": direction,
                    "model": "facebook/nllb-200-distilled-600M", "decoding": "beam4"}
            cat = it["category"]
            if cat in ("gender_pivot_trap", "role_swap") or (cat == "polarity_flip" and rng.random() < 0.5):
                piv = twin[tgt]                      # pivot loses the distinction
            elif cat.startswith("ambiguity"):
                piv = wrong_sense[tgt]
            else:
                piv = it[tgt]
            rows["nllb_direct"].append({**base, "system": "nllb_direct", "prediction": it[tgt],
                                        "pivot_en": None, "latency_ms": rng.uniform(80, 160)})
            rows["nllb_pivot"].append({**base, "system": "nllb_pivot", "prediction": piv,
                                       "pivot_en": it.get("en_ref") or "mock", "latency_ms": rng.uniform(170, 320)})
        for s_, r in rows.items():
            write_jsonl(out / "predictions" / f"{s_}_{src}_{tgt}_diag.jsonl", r)


def _verdict(rng, better, p_right, p_review=0.05):
    x = rng.random()
    if x < p_review:
        return "Review"
    if x < p_review + p_right:
        return better
    return "Tie" if rng.random() < 0.3 else ("B" if better == "A" else "A")


def judges_and_humans(out: Path, rng, items):
    ev = out / "evals"
    for jm, nc_review, quality in (("jev", 0.8, 0.85), ("gpt_mock", 0.35, 0.75)):
        rows = []
        for direction in ("ar->ru", "ru->ar"):
            work = [("flores_devtest", f"flores_devtest_{i + 1:04d}", None) for i in range(200)]
            work += [("diagnostic", it["id"], it["category"]) for it in items]
            for iset, iid, cat in work:
                a_is_direct = rng.random() < 0.5
                sa, sb = ("nllb_direct", "nllb_pivot") if a_is_direct else ("nllb_pivot", "nllb_direct")
                direct_label = "A" if a_is_direct else "B"
                better = direct_label if (iset == "diagnostic" or rng.random() < 0.7) else ("B" if a_is_direct else "A")
                if cat == "ambiguity_no_context":
                    r1 = "Review" if rng.random() < nc_review else better
                else:
                    r1 = _verdict(rng, better, quality - 0.1)
                r3 = r1 if rng.random() < 0.8 and r1 != "Review" else _verdict(rng, better, quality)
                consistent = rng.random() < 0.9
                rows.append({"id": iid, "item_set": iset, "direction": direction, "judge_model": jm,
                             "prompt_version": "mock", "system_A": sa, "system_B": sb,
                             "round1_blind": {"verdict": r1, "evidence": "mock"},
                             "round2_swapped": {"verdict_mapped_to_orig": r1 if consistent else "Review",
                                                "position_consistent": consistent},
                             "round3_with_ref": {"verdict": r3, "conflict_with_blind": r3 != r1,
                                                 "flag_for_bilingual_review": r3 != r1},
                             "cost_usd": round(rng.uniform(0.0005, 0.003), 5)})
        write_jsonl(ev / f"judge_{jm}.jsonl", rows)
    for annot, fname in (("shahem", "human_eval_ar.jsonl"), ("ibrahim", "human_eval_ru.jsonl")):
        rows = []
        for direction in ("ar->ru", "ru->ar"):
            for i in range(50):
                a_is_direct = rng.random() < 0.5
                sa, sb = ("nllb_direct", "nllb_pivot") if a_is_direct else ("nllb_pivot", "nllb_direct")
                direct_label = "A" if a_is_direct else "B"
                v = _verdict(rng, direct_label, 0.7)
                row = {"id": f"flores_devtest_{i + 1:04d}", "item_set": "flores_devtest", "direction": direction,
                       "annotator": annot, "system_A": sa, "system_B": sb, "verdict": v}
                if v in ("A", "B"):
                    row.update({"error_span": "mock span", "error_type": rng.choice(ERROR_TYPES),
                                "severity": rng.choice(["major", "minor"]), "note": "mock note"})
                rows.append(row)
        write_jsonl(ev / fname, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fl = flores_snapshot(a.out, rng)
    domain(a.out, rng, fl)
    predictions(a.out, rng, fl)
    diag_items = diagnostic_sheet(a.out)
    diag_predictions(a.out, rng, diag_items)
    judges_and_humans(a.out, rng, diag_items)
    print("mock data written to", a.out)
