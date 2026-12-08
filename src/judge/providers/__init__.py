"""Judge provider registry.

    from src.judge.providers import make_provider
    judge = make_provider("jev")          # or gemini / openai / anthropic / groq / openrouter / mock

Output file names follow CONTRACTS.md:  jev -> judge_jev.jsonl,  others -> judge_council_<key>.jsonl
"""
from src.judge.provider import JudgeProvider

PROVIDER_KEYS = ("jev", "gemini", "qwen", "cohere", "nvidia", "sambanova", "groq", "openrouter",
                 "openai", "anthropic", "mock", "mock_random")


def make_provider(key: str, model: str | None = None) -> JudgeProvider:
    if key == "jev":
        from src.judge.providers.jev import JevProvider
        return JevProvider(model)
    if key == "gemini":
        from src.judge.providers.llm import GeminiJudge
        return GeminiJudge(model)
    if key == "qwen":
        from src.judge.providers.qwen_local import QwenLocalJudge
        return QwenLocalJudge(model)
    if key == "cohere":
        from src.judge.providers.llm import CohereJudge
        return CohereJudge(model)
    if key == "anthropic":
        from src.judge.providers.llm import AnthropicJudge
        return AnthropicJudge(model)
    if key in ("openai", "groq", "openrouter", "nvidia", "sambanova"):
        from src.judge.providers.llm import OpenAICompatJudge
        return OpenAICompatJudge(key, model)
    if key == "mock":
        from src.judge.providers.mock import MockJudge
        return MockJudge()
    if key == "mock_random":
        from src.judge.providers.mock import RandomJudge
        return RandomJudge()
    raise ValueError(f"unknown judge {key!r}; choose from {PROVIDER_KEYS}")


def output_name(key: str) -> str:
    return "judge_jev.jsonl" if key == "jev" else f"judge_council_{key}.jsonl"
