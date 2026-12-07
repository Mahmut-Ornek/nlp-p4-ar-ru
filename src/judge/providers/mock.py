"""Offline mock judges for dry-runs and tests (no network, no cost, numbers mean nothing).

`mock`        heuristic: degenerate-output flags + length ratio (blind), chrF++ vs reference (round 3),
              with a small deterministic first-position bias so position-consistency is non-trivial.
`mock_random` seeded coin flips, useful to sanity-check kappa ~ 0.
"""
import hashlib
import random

from sacrebleu.metrics import CHRF

from src.eval.degenerate import HARD, flag_segment
from src.judge.provider import JudgeProvider, JudgeRequest, JudgeResponse

_CHRF = CHRF(word_order=2)


def _h(*parts) -> float:
    return int(hashlib.md5("|".join(parts).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class MockJudge(JudgeProvider):
    def __init__(self, name: str = "mock", position_bias: float = 3.0, tie_eps: float = 1.0):
        self.name, self.model = name, "heuristic-v1"
        self.position_bias, self.tie_eps = position_bias, tie_eps

    def _score(self, cand: str, req: JudgeRequest) -> float:
        if req.reference is not None:
            s = _CHRF.sentence_score(cand, [req.reference]).score
        else:
            ratio = len(cand) / max(1, len(req.source))
            s = 60 - 25 * abs(1.0 - ratio)
        if any(f in HARD for f in flag_segment(cand, req.source, req.tgt_lang, req.src_lang)):
            s -= 50
        return s + 4 * _h(cand, req.source)   # deterministic per-candidate noise

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        if req.candidate_a.strip() == req.candidate_b.strip():
            return JudgeResponse("Tie", "identical candidates", raw="mock", cost_usd=0.0)
        sa = self._score(req.candidate_a, req) + self.position_bias   # first-slot bias
        sb = self._score(req.candidate_b, req)
        d = sa - sb
        verdict = "Tie" if abs(d) < self.tie_eps else ("A" if d > 0 else "B")
        return JudgeResponse(verdict, f"mock score A={sa:.1f} B={sb:.1f}", raw="mock", cost_usd=0.0)


class RandomJudge(JudgeProvider):
    def __init__(self, name: str = "mock_random", seed: int = 0):
        self.name, self.model, self.seed = name, "random", seed

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        rng = random.Random(f"{self.seed}|{req.source}|{req.candidate_a}|{req.candidate_b}|{req.reference}")
        v = rng.choices(["A", "B", "Tie", "Review"], weights=[4, 4, 1, 1])[0]
        return JudgeResponse(v, "random", raw="mock", cost_usd=0.0)
