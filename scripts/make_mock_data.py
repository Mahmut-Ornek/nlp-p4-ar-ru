"""Synthetic stand-in data so the whole pipeline can be dry-run WITHOUT FLORES access.
Sentences are template-generated nonsense; numbers coming out of it mean nothing.

    python -m scripts.make_mock_data --out /tmp/mock
      /tmp/mock/flores_snapshot/{dev,devtest}/{arb_Arab,rus_Cyrl,eng_Latn}.parquet
      /tmp/mock/domain.jsonl            (with planted duplicates + planted FLORES leaks)
      /tmp/mock/predictions/*.jsonl     (direct, pivot, and a deliberately broken system)
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.io import write_jsonl  # noqa: E402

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fl = flores_snapshot(a.out, rng)
    domain(a.out, rng, fl)
    predictions(a.out, rng, fl)
    print("mock data written to", a.out)
