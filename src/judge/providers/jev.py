"""Jev (TypeSafe AI, System One model) judge.

Jev does not write text. One request = one `state` + typed questions, answered in parallel:
  * `verdict`    Choice over A / B / Tie / Review  (+ per-option probabilities, confidence)
  * `ambiguous`  Companion Noul checking whether the source is genuinely unresolved without context
  * 8 Nouls      meaning / details / gender / complete, for each candidate  -> our "evidence"
If the winning option's probability is below JEV_REVIEW_THRESHOLD, or `ambiguous` >=
JEV_AMBIGUOUS_THRESHOLD, the verdict becomes `Review` (calibrated abstention).

API: POST https://api.typesafe.ai/v1/systemone  (docs: https://docs.typesafe.ai)
Price: input tokens only, $0.042 per 1M (Jev 1.13/1.14); output tokens are free.
Env: TYPESAFE_API_KEY (required), TYPESAFE_BASE_URL (default https://api.typesafe.ai),
     JEV_MODEL (default jev-latest), JEV_REVIEW_THRESHOLD (0.5),
     JEV_AMBIGUOUS_THRESHOLD (0.85), JEV_PRICE_PER_MTOK (0.042)
"""
import json
import os

from src.judge.prompts import JEV_CHECKS, jev_questions, jev_state
from src.judge.provider import JudgeRequest, JudgeResponse
from src.judge.providers.base import HttpJudge, env_float, env_key

DEFAULT_JEV_BASE = "https://api.typesafe.ai"


def summarise_jev(answers: dict, threshold: float, ambig_threshold: float = 0.85) -> tuple[str, str]:
    """Jev `answers` dict -> (verdict, evidence string). Pure function (unit-tested)."""
    v = answers["verdict"]
    probs = v.get("probabilities") or {}
    choice = v.get("choice")
    top = max(probs.values()) if probs else float(v.get("confidence") or 0.0)
    verdict = choice if choice in ("A", "B", "Tie", "Review") else "Review"
    ambig = (answers.get("ambiguous") or {}).get("noul")
    reasons = []
    if top < threshold:
        verdict = "Review"
        reasons.append(f"p_max={top:.2f}<{threshold}")
    if ambig is not None and ambig >= ambig_threshold:
        verdict = "Review"
        reasons.append(f"ambig={ambig:.2f}>={ambig_threshold}")
    checks = []
    for cand in ("A", "B"):
        parts = [f"{k}={answers[f'{cand}_{k}']['noul']:.2f}" for k in JEV_CHECKS
                 if f"{cand}_{k}" in answers and "noul" in answers[f"{cand}_{k}"]]
        checks.append(f"{cand}[{' '.join(parts)}]")
    p = " ".join(f"{k}={probs[k]:.2f}" for k in ("A", "B", "Tie", "Review") if k in probs)
    amb_tag = f" ambig={ambig:.2f}" if ambig is not None else ""
    reason_tag = f" ({', '.join(reasons)} -> Review)" if reasons else ""
    evidence = f"jev choice={choice} p({p}){amb_tag}{reason_tag}; " + "; ".join(checks)
    return verdict, evidence


class JevProvider(HttpJudge):
    rpm = 0.0

    def __init__(self, model: str | None = None):
        super().__init__()
        self.model = model or os.environ.get("JEV_MODEL", "jev-latest")
        self.name = "jev"
        base = os.environ.get("TYPESAFE_BASE_URL", DEFAULT_JEV_BASE).rstrip("/")
        self.url = f"{base}/v1/systemone"
        self.threshold = env_float("JEV_REVIEW_THRESHOLD", 0.5)
        self.ambig_threshold = env_float("JEV_AMBIGUOUS_THRESHOLD", 0.85)
        self.price_in = env_float("JEV_PRICE_PER_MTOK", 0.042)
        self.resolved_model = None   # e.g. "jev-1.14.0", filled from the first response

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        payload = {"model": self.model,
                   "state": jev_state(req.source, req.candidate_a, req.candidate_b, req.src_lang,
                                      req.tgt_lang, req.reference, req.context),
                   "questions": jev_questions()}
        resp = self.post_json(self.url, payload, {"Authorization": f"Bearer {env_key('TYPESAFE_API_KEY')}"})
        self.resolved_model = resp.get("model", self.resolved_model)
        usage = resp.get("usage") or {}
        cost = usage.get("input_tokens", 0) * self.price_in / 1e6
        verdict, evidence = summarise_jev(resp["answers"], self.threshold, self.ambig_threshold)
        return JudgeResponse(verdict=verdict, evidence=evidence,
                             raw=json.dumps(resp, ensure_ascii=False), cost_usd=cost)
