"""Run NLLB direct / English-pivot systems and write contract-B prediction files.

    python -m src.models.run_inference --item-sets flores_devtest domain_test diagnostic
    python -m src.models.run_inference --item-sets flores_devtest --decoding greedy      # ablation
    python -m src.models.run_inference --item-sets flores_devtest --limit 20 --out-dir <tmp>   # smoke test

Output: outputs/predictions/{system}_{src}_{tgt}{suffix}.jsonl, one file per system x direction x item_set
(suffix: "" flores_devtest, "_domain" domain_test, "_diag" diagnostic, "_<item_set>" otherwise).
FLORES source/reference text is never written (license); scripts join it from data/ by id.
A run log with hardware, versions and runtime goes to outputs/model_runs/.
"""
import argparse
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DIRECTIONS, ITEM_SETS, PRED, ROOT, SEED, split_direction  # noqa: E402
from src.common.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.common.schemas import Prediction  # noqa: E402

ROUTES = ("direct", "pivot")
SUFFIX = {"flores_devtest": "", "domain_test": "_domain", "diagnostic": "_diag"}


def system_name(route: str, decoding: str, tag: str = "") -> str:
    name = f"nllb_{route}"
    if decoding != "beam4":
        name += f"_{decoding}"
    return name + (f"_{tag}" if tag else "")


def out_path(out_dir: Path, system: str, direction: str, item_set: str) -> Path:
    src, tgt = split_direction(direction)
    return out_dir / f"{system}_{src}_{tgt}{SUFFIX.get(item_set, '_' + item_set)}.jsonl"


def source_text(item: dict, src: str) -> str:
    """Contract A: ambiguity_with_context input is context_<src> + ' ' + <src>."""
    if item.get("category") == "ambiguity_with_context" and item.get(f"context_{src}"):
        return f"{item[f'context_{src}']} {item[src]}"
    return item[src]


def build_records(items, direction, system, model_id, decoding, preds, lat, pivot_en=None):
    rows = []
    for k, it in enumerate(items):
        rec = {"id": it["id"], "item_set": it["item_set"], "direction": direction, "system": system,
               "model": model_id, "decoding": decoding, "prediction": preds[k],
               "pivot_en": pivot_en[k] if pivot_en is not None else None,
               "latency_ms": round(lat[k], 2)}
        Prediction.model_validate(rec)  # fail fast on contract violations
        rows.append(rec)
    return rows


def run_system(tr, items, direction, route, decoding, batch_size):
    src, tgt = split_direction(direction)
    texts = [source_text(it, src) for it in items]
    if route == "direct":
        hop = tr.translate(texts, src, tgt, decoding, batch_size)
        return hop.texts, hop.latency_ms, None
    h1 = tr.translate(texts, src, "en", decoding, batch_size)
    h2 = tr.translate(h1.texts, "en", tgt, decoding, batch_size)
    return h2.texts, [a + b for a, b in zip(h1.latency_ms, h2.latency_ms)], h1.texts


def _pkg(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def hardware(tr) -> dict:
    hw = {"device": tr.device, "cpu": platform.processor(), "os": platform.platform(),
          "python": platform.python_version(),
          **{k: _pkg(k) for k in ("torch", "transformers", "peft")}}
    if tr.device == "cuda":
        hw["gpu"] = tr.torch.cuda.get_device_name(0)
        hw["cuda"] = tr.torch.version.cuda
    return hw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item-sets", nargs="+", default=["flores_devtest", "domain_test", "diagnostic"])
    ap.add_argument("--directions", nargs="+", default=DIRECTIONS, choices=DIRECTIONS)
    ap.add_argument("--routes", nargs="+", default=list(ROUTES), choices=ROUTES)
    ap.add_argument("--decoding", default="beam4", choices=["beam4", "greedy"])
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; system becomes nllb_lora")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="16 for committed runs; 1 only for the true per-sentence latency probe")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--max-gpu-frac", type=float, default=0.6,
                    help="cap on the share of GPU memory PyTorch may use (keeps the laptop responsive)")
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke tests)")
    ap.add_argument("--out-dir", type=Path, default=PRED)
    ap.add_argument("--log-dir", type=Path, default=ROOT / "outputs" / "model_runs")
    a = ap.parse_args(argv)

    import torch
    torch.manual_seed(SEED)
    from src.models.nllb import NLLBTranslator

    tr = NLLBTranslator(a.model, adapter=a.adapter, fp16=a.fp16, max_gpu_frac=a.max_gpu_frac)
    tr.warmup()
    hw = hardware(tr)
    print(f"device={tr.device} {hw.get('gpu', '')} decoding={a.decoding} batch={a.batch_size}")

    runs = []
    t_all = time.perf_counter()
    for item_set in a.item_sets:
        path = ITEM_SETS[item_set]
        if not path.exists():
            print(f"SKIP {item_set}: {path} not found")
            continue
        items = read_jsonl(path)[: a.limit] if a.limit else read_jsonl(path)
        for direction in a.directions:
            for route in a.routes:
                if a.adapter:
                    if route == "pivot":
                        continue
                    system = "nllb_lora" + ("" if a.decoding == "beam4" else f"_{a.decoding}")
                else:
                    system = system_name(route, a.decoding)
                t0 = time.perf_counter()
                preds, lat, piv = run_system(tr, items, direction, route, a.decoding, a.batch_size)
                wall = time.perf_counter() - t0
                rows = build_records(items, direction, system, tr.model_id, a.decoding, preds, lat, piv)
                f = out_path(a.out_dir, system, direction, item_set)
                write_jsonl(f, rows)
                run = {"file": f.name, "item_set": item_set, "direction": direction, "system": system,
                       "n": len(rows), "wall_s": round(wall, 1),
                       "latency_ms_mean": round(statistics.mean(lat), 1),
                       "latency_ms_median": round(statistics.median(lat), 1),
                       "empty_outputs": sum(not p for p in preds),
                       "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)
                       if tr.device == "cuda" else None}
                if tr.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                runs.append(run)
                print(f"  {item_set:15s} {direction} {system:22s} n={run['n']:5d} "
                      f"wall={run['wall_s']:7.1f}s  mean={run['latency_ms_mean']:7.1f}ms  vram={run['peak_vram_gb']}GB")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = {"created_utc": stamp, "model": tr.model_id, "decoding": a.decoding,
           "max_gpu_frac": a.max_gpu_frac,
           "batch_size": a.batch_size, "fp16": a.fp16, "max_new_tokens": tr.max_new_tokens,
           "limit": a.limit, "seed": SEED, "hardware": hw,
           "latency_note": "per-sentence ms = CUDA-synchronised generate() time / batch size; "
                           "pivot = both hops summed; model load and warm-up excluded",
           "total_wall_s": round(time.perf_counter() - t_all, 1), "runs": runs}
    if a.limit is None:
        write_json(a.log_dir / f"run_{a.decoding}_{'lora' if a.adapter else 'base'}_{stamp}.json", log)
    return log


if __name__ == "__main__":
    main()
