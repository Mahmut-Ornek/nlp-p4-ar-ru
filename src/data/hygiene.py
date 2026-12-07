"""Duplicate grouping, FLORES leakage check and document-level splitting.

Policy (week 11, slide 20): the original, its forwarded copy and near-duplicates form ONE
group; a whole group goes to one split. Concretely:
  1. two sentences are linked if their normalised Arabic OR Russian side is identical
     (exact) or has char-5gram MinHash Jaccard >= NEAR_DUP_THRESHOLD (near);
  2. any link between two documents merges those documents into one group (union-find);
  3. groups -- never single sentences -- are assigned to train/dev/test.
"""
import random
from collections import defaultdict
from functools import lru_cache

from datasketch import MinHash, MinHashLSH

from src.common.textnorm import norm_for_dedup

NEAR_DUP_THRESHOLD = 0.8
NUM_PERM = 64
SHINGLE = 5


class UnionFind:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@lru_cache(maxsize=200_000)
def _minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM, seed=1)
    t = f" {text} "
    grams = {t[i:i + SHINGLE] for i in range(max(1, len(t) - SHINGLE + 1))}
    m.update_batch([g.encode("utf-8") for g in grams])
    return m


class NearDupIndex:
    """MinHash-LSH over normalised strings. Keys are stored and returned as str.
    LSH only proposes candidates; we confirm each with the estimated Jaccard."""

    def __init__(self, threshold: float = NEAR_DUP_THRESHOLD):
        self.lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self.sigs: dict[str, MinHash] = {}
        self.threshold = threshold

    def add(self, key, norm_text: str):
        key = str(key)
        if key in self.sigs:
            return
        m = _minhash(norm_text)
        self.sigs[key] = m
        self.lsh.insert(key, m)

    def query(self, norm_text: str) -> list[tuple[str, float]]:
        m = _minhash(norm_text)
        out = []
        for k in self.lsh.query(m):
            j = m.jaccard(self.sigs[k])
            if j >= self.threshold:
                out.append((k, j))
        return out


def flores_leak_filter(rows: list[dict], flores_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop domain rows whose ar or ru side (exact or near) matches any FLORES sentence."""
    exact = set()
    idx = NearDupIndex()
    for i, fr in enumerate(flores_rows):
        for lang in ("ar", "ru"):
            n = norm_for_dedup(fr[lang])
            exact.add(n)
            idx.add(f"{i}_{lang}", n)
    kept, quarantined = [], []
    for r in rows:
        hit = None
        for lang in ("ar", "ru"):
            n = norm_for_dedup(r[lang])
            if n in exact:
                hit = ("exact", lang)
                break
            if idx.query(n):
                hit = ("near", lang)
                break
        if hit:
            quarantined.append({**r, "_leak": f"{hit[0]}:{hit[1]}"})
        else:
            kept.append(r)
    return kept, quarantined


def group_documents(rows: list[dict]) -> tuple[dict[str, str], dict]:
    """Return doc_id -> group_id, plus link statistics."""
    uf = UnionFind()
    for r in rows:
        uf.find(r["doc_id"])
    stats = {"exact_links": 0, "near_links": 0, "cross_doc_links": 0}
    for lang in ("ar", "ru"):
        first_seen: dict[str, int] = {}
        idx = NearDupIndex()
        for i, r in enumerate(rows):
            n = norm_for_dedup(r[lang])
            if n in first_seen:
                j = first_seen[n]
                stats["exact_links"] += 1
                if rows[j]["doc_id"] != r["doc_id"]:
                    stats["cross_doc_links"] += 1
                uf.union(rows[j]["doc_id"], r["doc_id"])
                continue
            first_seen[n] = i
            for k, _ in idx.query(n):
                j = int(k)
                stats["near_links"] += 1
                if rows[j]["doc_id"] != r["doc_id"]:
                    stats["cross_doc_links"] += 1
                uf.union(rows[j]["doc_id"], r["doc_id"])
            idx.add(i, n)
    doc2group = {d: f"g{uf.find(d)}" for d in uf.parent}
    stats["n_docs"] = len(doc2group)
    stats["n_groups"] = len(set(doc2group.values()))
    return doc2group, stats


def drop_exact_duplicates(rows: list[dict]) -> tuple[list[dict], int]:
    """Keep the first occurrence of each (norm ar, norm ru) pair."""
    seen, kept = set(), []
    for r in rows:
        k = (norm_for_dedup(r["ar"]), norm_for_dedup(r["ru"]))
        if k not in seen:
            seen.add(k)
            kept.append(r)
    return kept, len(rows) - len(kept)


def split_by_group(rows: list[dict], doc2group: dict[str, str], dev_frac: float,
                   test_frac: float, seed: int) -> dict[str, list[dict]]:
    by_group = defaultdict(list)
    for r in rows:
        by_group[doc2group[r["doc_id"]]].append(r)
    groups = sorted(by_group)
    random.Random(seed).shuffle(groups)
    total = len(rows)
    quota = {"test": test_frac * total, "dev": dev_frac * total}
    out = {"train": [], "dev": [], "test": []}
    for g in groups:
        for name in ("test", "dev"):
            if len(out[name]) < quota[name]:
                out[name].extend(by_group[g])
                break
        else:
            out["train"].extend(by_group[g])
    return out


def cross_split_overlap(splits: dict[str, list[dict]]) -> dict:
    """Verification after splitting: exact + near overlaps between splits (should all be 0)."""
    names = list(splits)
    res = {}
    for a_i, a in enumerate(names):
        for b in names[a_i + 1:]:
            exact = near = 0
            for lang in ("ar", "ru"):
                a_norm = [norm_for_dedup(r[lang]) for r in splits[a]]
                a_set = set(a_norm)
                idx = NearDupIndex()
                for i, n in enumerate(a_norm):
                    idx.add(i, n)
                for r in splits[b]:
                    n = norm_for_dedup(r[lang])
                    if n in a_set:
                        exact += 1
                    elif idx.query(n):
                        near += 1
            docs_a = {r["doc_id"] for r in splits[a]}
            shared_docs = len(docs_a & {r["doc_id"] for r in splits[b]})
            res[f"{a}|{b}"] = {"exact": exact, "near": near, "shared_doc_ids": shared_docs}
    return res
