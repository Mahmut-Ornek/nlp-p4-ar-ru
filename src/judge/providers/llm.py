"""Chat-LLM council members. All stdlib HTTP, all temperature 0, all JSON-mode where supported.

| key        | API                                   | key env            | default model                    |
|------------|---------------------------------------|--------------------|----------------------------------|
| gemini     | Google Gemini generateContent         | GEMINI_API_KEY     | gemini-3.5-flash-lite            |
| cohere     | Cohere v2/chat                        | COHERE_API_KEY     | command-a-03-2025                |
| nvidia     | NVIDIA Build (OpenAI-compatible)      | NVIDIA_API_KEY     | mistralai/mistral-large-4-1t-a52b|
| sambanova  | SambaNova Cloud (OpenAI-compatible)   | SAMBANOVA_API_KEY  | Meta-Llama-3.3-70B-Instruct      |
| groq       | Groq (OpenAI-compatible)              | GROQ_API_KEY       | llama-3.3-70b-versatile          |
| openrouter | OpenRouter (OpenAI-compatible)        | OPENROUTER_API_KEY | qwen/qwen-2.5-72b-instruct       |
| openai     | OpenAI chat/completions               | OPENAI_API_KEY     | gpt-4o-mini                      |
| anthropic  | Anthropic messages                    | ANTHROPIC_API_KEY  | claude-haiku-4-5                 |

Override the model with <KEY>_MODEL (e.g. GEMINI_MODEL=gemini-2.5-flash-lite), prices with
<KEY>_PRICE_IN / <KEY>_PRICE_OUT (USD per 1M tokens), throttling with <KEY>_RPM.
Model names change over time: check the provider's model list if you get HTTP 404.
"""
import os

from src.judge.providers.base import ChatLLMJudge, ProviderError, env_float, env_key

# key: (default model, price_in, price_out, default rpm)   -- list prices, Dec 2026 check before use
DEFAULTS = {
    "gemini": ("gemini-3.5-flash-lite", 0.10, 0.40, 9),
    "cohere": ("command-a-03-2025", 0.0, 0.0, 18),
    "nvidia": ("mistralai/mistral-large-4-1t-a52b", 0.0, 0.0, 25),
    "sambanova": ("Meta-Llama-3.3-70B-Instruct", 0.0, 0.0, 20),
    "openai": ("gpt-4o-mini", 0.15, 0.60, 0),
    "anthropic": ("claude-haiku-4-5", 1.00, 5.00, 0),
    "groq": ("llama-3.3-70b-versatile", 0.59, 0.79, 25),
    "openrouter": ("qwen/qwen-2.5-72b-instruct", 0.12, 0.39, 15),
}


def _configure(obj, key: str, model: str | None):
    m, pin, pout, rpm = DEFAULTS[key]
    up = key.upper()
    obj.name = key
    obj.model = model or os.environ.get(f"{up}_MODEL", m)
    obj.price_in = env_float(f"{up}_PRICE_IN", pin)
    obj.price_out = env_float(f"{up}_PRICE_OUT", pout)
    obj.rpm = env_float(f"{up}_RPM", rpm)


class OpenAICompatJudge(ChatLLMJudge):
    BASE = {
        "openai": "https://api.openai.com/v1",
        "groq": "https://api.groq.com/openai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "nvidia": "https://integrate.api.nvidia.com/v1",
        "sambanova": "https://api.sambanova.ai/v1",
    }

    def __init__(self, key: str = "openai", model: str | None = None):
        super().__init__()
        _configure(self, key, model)
        self.base_url = os.environ.get(f"{key.upper()}_BASE_URL", self.BASE[key])
        self.key_env = f"{key.upper()}_API_KEY"
        self._plain = False   # set after a 400 on temperature/response_format (reasoning models)

    def _complete(self, system, user):
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if not self._plain:
            payload.update(temperature=0, response_format={"type": "json_object"})
        try:
            r = self.post_json(f"{self.base_url}/chat/completions", payload,
                               {"Authorization": f"Bearer {env_key(self.key_env)}"})
        except ProviderError as e:
            if e.status == 400 and not self._plain and ("temperature" in e.body or "response_format" in e.body):
                self._plain = True
                return self._complete(system, user)
            raise
        text = r["choices"][0]["message"].get("content") or ""
        u = r.get("usage") or {}
        return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


class AnthropicJudge(ChatLLMJudge):
    def __init__(self, model: str | None = None):
        super().__init__()
        _configure(self, "anthropic", model)

    def _complete(self, system, user):
        payload = {"model": self.model, "max_tokens": 600, "temperature": 0, "system": system,
                   "messages": [{"role": "user", "content": user}]}
        r = self.post_json("https://api.anthropic.com/v1/messages", payload,
                           {"x-api-key": env_key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        u = r.get("usage") or {}
        return text, u.get("input_tokens", 0), u.get("output_tokens", 0)


class GeminiJudge(ChatLLMJudge):
    def __init__(self, model: str | None = None):
        super().__init__()
        _configure(self, "gemini", model)
        # 2.5-flash "thinks" by default (billed as output). 0 disables it; set -1 for dynamic.
        self.thinking_budget = os.environ.get("GEMINI_THINKING_BUDGET", "0")

    def _complete(self, system, user):
        gen = {"temperature": 0, "responseMimeType": "application/json"}
        if self.thinking_budget not in ("", "none") and "2.5" in self.model:
            gen["thinkingConfig"] = {"thinkingBudget": int(self.thinking_budget)}
        payload = {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"role": "user", "parts": [{"text": user}]}],
                   "generationConfig": gen}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        r = self.post_json(url, payload, {"x-goog-api-key": env_key("GEMINI_API_KEY")})
        cands = r.get("candidates") or []
        text = "".join(p.get("text", "") for p in (cands[0].get("content", {}).get("parts", []) if cands else []))
        u = r.get("usageMetadata") or {}
        tout = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        return text, u.get("promptTokenCount", 0), tout


class CohereJudge(ChatLLMJudge):
    def __init__(self, model: str | None = None):
        super().__init__()
        _configure(self, "cohere", model)
        self._plain = False

    def _complete(self, system, user):
        payload = {"model": self.model, "temperature": 0,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if not self._plain:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = self.post_json("https://api.cohere.com/v2/chat", payload,
                               {"Authorization": f"Bearer {env_key('COHERE_API_KEY')}"})
        except ProviderError as e:
            if e.status == 400 and not self._plain and "response_format" in e.body:
                self._plain = True
                return self._complete(system, user)
            raise
        blocks = (r.get("message") or {}).get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        meta = r.get("meta") or {}
        u = meta.get("tokens") or meta.get("billed_units") or {}
        return text, u.get("input_tokens", 0), u.get("output_tokens", 0)
