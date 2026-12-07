"""Shared HTTP plumbing for judge providers: stdlib only (no SDKs), so CI needs no extra packages.

Retries 429 / 5xx / 529 with exponential backoff (honours `retry-after`), and optionally throttles
to a requests-per-minute limit (free tiers of Gemini / Groq are rate limited).
"""
import json
import os
import random
import time
import urllib.error
import urllib.request
from abc import abstractmethod
from typing import Optional

from src.judge.prompts import chat_messages, parse_llm_json
from src.judge.provider import JudgeProvider, JudgeRequest, JudgeResponse

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class ProviderError(RuntimeError):
    def __init__(self, msg: str, status: Optional[int] = None, body: str = ""):
        super().__init__(msg)
        self.status, self.body = status, body


def env_key(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        raise ProviderError(f"missing API key: set {name} in .env (see .env.example)")
    return v


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class HttpJudge(JudgeProvider):
    """Base class: one `judge()` call == one fresh, stateless HTTP request."""
    name = "http"
    model = ""
    rpm = 0.0             # 0 = no client-side throttling
    timeout = 120
    max_retries = 6

    def __init__(self):
        self._last_call = 0.0

    # ---- low level
    def _throttle(self):
        if self.rpm and self.rpm > 0:
            gap = 60.0 / self.rpm
            wait = self._last_call + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.monotonic()

    def post_json(self, url: str, payload: dict, headers: dict) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs = {"Content-Type": "application/json", **headers}
        for attempt in range(self.max_retries + 1):
            self._throttle()
            req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")
                if e.code in RETRY_STATUS and attempt < self.max_retries:
                    ra = e.headers.get("retry-after") if e.headers else None
                    try:
                        delay = float(ra) if ra else 2 ** attempt + random.random()
                    except ValueError:
                        delay = 2 ** attempt + random.random()
                    time.sleep(min(delay, 90))
                    continue
                raise ProviderError(f"{self.name}: HTTP {e.code}: {body[:500]}", e.code, body) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt + random.random())
                    continue
                raise ProviderError(f"{self.name}: network error {e}") from e
        raise ProviderError(f"{self.name}: retries exhausted")


class ChatLLMJudge(HttpJudge):
    """Generative LLM judge: sends the text prompt, parses the JSON verdict.

    Subclasses implement `_complete(system, user) -> (text, input_tokens, output_tokens)`.
    Prices are USD per 1M tokens (list price; free-tier calls still log the list-price equivalent).
    """
    price_in = 0.0
    price_out = 0.0
    max_parse_retries = 1

    @abstractmethod
    def _complete(self, system: str, user: str) -> tuple[str, int, int]:
        ...

    def cost(self, tin: int, tout: int) -> float:
        return (tin * self.price_in + tout * self.price_out) / 1e6

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        system, user = chat_messages(req.source, req.candidate_a, req.candidate_b, req.src_lang,
                                     req.tgt_lang, req.reference, req.context)
        total_cost, raws = 0.0, []
        for _ in range(self.max_parse_retries + 1):
            text, tin, tout = self._complete(system, user)
            total_cost += self.cost(tin, tout)
            raws.append(text)
            verdict, evidence, _ = parse_llm_json(text)
            if verdict is not None:
                return JudgeResponse(verdict=verdict, evidence=evidence or "(no evidence given)",
                                     raw="\n---retry---\n".join(raws), cost_usd=total_cost)
        # unparseable twice -> abstain, keep the raw text for audit
        return JudgeResponse(verdict="Review", evidence="parse_error: judge output was not valid JSON",
                             raw="\n---retry---\n".join(raws), cost_usd=total_cost)
