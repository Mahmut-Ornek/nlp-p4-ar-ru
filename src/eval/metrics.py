"""Corpus metrics with paired bootstrap resampling (Koehn 2004).

All systems of one (item_set, direction) group are resampled with the SAME index matrix,
so per-system CIs and pairwise deltas come from the same 1,000 resampled test sets.
Scores are recomputed from sacrebleu's sufficient statistics (exactly what
`sacrebleu --paired-bs` does), so a resample costs microseconds, not a full rescoring.

p-value: same definition as sacrebleu/Moses -- shift the bootstrap |delta| distribution to
mean zero and count how often it exceeds the observed |delta|; p = (c+1)/(n+1).
"""
from dataclasses import dataclass

import numpy as np
from sacrebleu.metrics import BLEU, CHRF


def make_metrics(bleu_tokenizers=("13a",)) -> dict:
    m = {f"bleu_{tok}": BLEU(tokenize=tok) for tok in bleu_tokenizers}
    m["chrf++"] = CHRF(word_order=2)
    return m


@dataclass
class SystemStats:
    score: float
    stats: np.ndarray          # (n_segments, n_stats)
    signature: str


def corpus_stats(metric, hyps: list[str], refs: list[str]) -> SystemStats:
    score = metric.corpus_score(hyps, [refs])
    st = np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype="float64")
    return SystemStats(score=score.score, stats=st, signature=metric.get_signature().format())


def resample_scores(metric, stats: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.array([metric._compute_score_from_stats(list(stats[row].sum(0))).score for row in idx])


def bootstrap_index(n_segments: int, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_segments, size=(n_samples, n_segments))


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def paired_test(samples_a: np.ndarray, samples_b: np.ndarray, score_a: float, score_b: float,
                level: float = 0.95) -> dict:
    observed = score_b - score_a
    deltas = samples_b - samples_a
    abs_d = np.abs(deltas)
    shifted = abs_d - abs_d.mean()
    p = (int(np.sum(shifted > abs(observed))) + 1) / (len(deltas) + 1)
    if np.allclose(deltas, 0) and abs(observed) < 1e-12:
        p = 1.0  # identical outputs: the Moses formula would wrongly return 1/(n+1)
    lo, hi = ci(deltas, level)
    return {"delta_b_minus_a": round(observed, 3), "delta_ci": [round(lo, 3), round(hi, 3)],
            "p_value": round(p, 4), "b_better_in_resamples": round(float(np.mean(deltas > 0)), 4)}
