"""Interface stub for Tuğra's judge engine (owner: Tuğra).

Mahmut fixes only the *shape* here so the eval/kappa code can be written against it.
Implementations (JevProvider, OpenAIProvider, ...) live in src/judge/providers/.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Optional

Verdict = Literal["A", "B", "Tie", "Review"]


@dataclass
class JudgeRequest:
    source: str
    candidate_a: str
    candidate_b: str
    src_lang: str                      # "ar" | "ru"
    tgt_lang: str
    reference: Optional[str] = None    # None in rounds 1-2, filled in round 3
    context: Optional[str] = None      # preceding sentence, diagnostic items only


@dataclass
class JudgeResponse:
    verdict: Verdict
    evidence: str
    raw: str                           # full model output, kept for audit
    cost_usd: float = 0.0


class JudgeProvider(ABC):
    name: str                          # goes into JudgeRecord.judge_model

    @abstractmethod
    def judge(self, req: JudgeRequest) -> JudgeResponse:
        """One stateless call == one fresh session. Never reuse chat history across rounds."""
