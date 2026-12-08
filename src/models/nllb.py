"""NLLB-200 translator used for every system (direct, pivot, LoRA) so only the route changes.

Latency is wall-clock time of `generate` per batch (CUDA-synchronised) divided by the batch size.
Committed runs use batch 16 (per-step overhead dominates at batch 1: ~1.4 s vs ~0.25 s per
sentence on an RTX 4070 Laptop); --batch-size 1 gives true single-sentence latency.

GPU memory: PyTorch is capped at `max_gpu_frac` of the card (default 0.6) so the laptop display
keeps VRAM. A batch that hits the cap is retried as two halves (smaller batch, same decoding; each half is
timed on its own), and the allocator cache is released after every call.
"""
import time
from dataclasses import dataclass

from src.common.config import LANGS

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
DECODING = {"beam4": {"num_beams": 4}, "greedy": {"num_beams": 1}}


@dataclass
class Hop:
    texts: list[str]
    latency_ms: list[float]


class NLLBTranslator:
    def __init__(self, model_name: str = DEFAULT_MODEL, adapter: str | None = None,
                 device: str | None = None, fp16: bool = False, max_new_tokens: int = 256,
                 max_gpu_frac: float = 0.6):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and max_gpu_frac:
            torch.cuda.set_per_process_memory_fraction(max_gpu_frac)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, dtype=torch.float16 if fp16 and self.device == "cuda" else torch.float32)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()
        model.generation_config.max_length = None  # we pass max_new_tokens explicitly
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.model_id = model_name + (f"+{adapter}" if adapter else "")

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def translate(self, texts: list[str], src: str, tgt: str, decoding: str = "beam4",
                  batch_size: int = 1) -> Hop:
        """src/tgt are short codes (ar, ru, en)."""
        self.tok.src_lang = LANGS[src]
        bos = self.tok.convert_tokens_to_ids(LANGS[tgt])
        out, lat = [], []
        for i in range(0, len(texts), batch_size):
            o, l = self._generate(texts[i:i + batch_size], bos, decoding)
            out.extend(o)
            lat.extend(l)
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        return Hop(out, lat)

    def _generate(self, batch: list[str], bos: int, decoding: str) -> tuple[list[str], list[float]]:
        enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                       max_length=512).to(self.device)
        gen, oom = None, False
        try:
            self._sync()
            t0 = time.perf_counter()
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, forced_bos_token_id=bos,
                                          max_new_tokens=self.max_new_tokens, **DECODING[decoding])
            self._sync()
        except self.torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            oom = True
        if oom:
            # Retry OUTSIDE the except block: while it is active, the exception's traceback keeps
            # the failed forward pass's activations alive and the halves would OOM as well.
            del enc
            self.torch.cuda.empty_cache()
            mid = len(batch) // 2
            a, la = self._generate(batch[:mid], bos, decoding)
            b, lb = self._generate(batch[mid:], bos, decoding)
            return a + b, la + lb
        dt = (time.perf_counter() - t0) * 1000 / len(batch)
        texts = [s.strip() for s in self.tok.batch_decode(gen, skip_special_tokens=True)]
        return texts, [dt] * len(batch)

    def warmup(self):
        """One throwaway call so CUDA init / kernel compilation is not billed to the first sentence."""
        self.translate(["مرحبا بالعالم."], "ar", "ru", "greedy")
