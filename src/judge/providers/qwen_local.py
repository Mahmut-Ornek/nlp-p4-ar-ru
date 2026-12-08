"""Local / Colab open-weights judge using Hugging Face Transformers (default: Qwen/Qwen2.5-7B-Instruct).

Runs with zero API key and zero cost on a free Google Colab T4 GPU (15 GB VRAM) using 4-bit NF4
quantization when `bitsandbytes` is installed, or standard FP16/BF16 otherwise.
`torch` and `transformers` are imported lazily so CI and CPU-only runs stay lightweight.

Env:
    QWEN_MODEL      (default: Qwen/Qwen2.5-7B-Instruct)
    QWEN_LOAD_4BIT  ("1" default when CUDA + bitsandbytes available; set "0" for FP16/BF16)
    QWEN_MAX_TOKENS (default: 256)
"""
import os

from src.judge.providers.base import ChatLLMJudge, ProviderError

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


class QwenLocalJudge(ChatLLMJudge):
    price_in = 0.0
    price_out = 0.0
    rpm = 0.0

    def __init__(self, model: str | None = None):
        super().__init__()
        self.name = "qwen"
        self.model = model or os.environ.get("QWEN_MODEL", DEFAULT_MODEL)
        self.max_new_tokens = int(os.environ.get("QWEN_MAX_TOKENS", "256"))
        self.load_4bit = os.environ.get("QWEN_LOAD_4BIT", "1") != "0"
        self._tokenizer = None
        self._hf_model = None

    def _load(self):
        if self._hf_model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ProviderError(
                "qwen judge needs torch + transformers (run on Colab T4 or install requirements-models.txt)"
            ) from e

        kwargs: dict = {"device_map": "auto"}
        if self.load_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = "auto"

        print(f"[qwen] loading {self.model} (4bit={'quantization_config' in kwargs})...")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._hf_model = AutoModelForCausalLM.from_pretrained(self.model, **kwargs)
        self._hf_model.eval()

    def _complete(self, system: str, user: str) -> tuple[str, int, int]:
        self._load()
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self._hf_model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = out[0][in_len:]
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text, int(in_len), int(len(gen_ids))
