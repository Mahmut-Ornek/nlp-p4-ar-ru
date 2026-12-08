"""Bonus: LoRA domain adaptation of NLLB-200 on the UN corpus (base weights frozen).

    python -m src.models.train_lora                      # full run -> checkpoints/lora_domain/
    python -m src.models.train_lora --max-steps 30       # smoke test
    python -m src.models.run_inference --adapter checkpoints/lora_domain --routes direct \
        --item-sets domain_test flores_devtest diagnostic        # -> nllb_lora_* predictions

Data policy (data/manifest.json): trains ONLY on domain_train, early-stops on domain_dev loss.
domain_test and FLORES+ are never seen. One adapter serves both directions: every training pair
is used as ar->ru and as ru->ar (NLLB language tags tell the model which way to go).
"""
import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DATA, LANGS, ROOT, SEED  # noqa: E402
from src.common.io import read_jsonl, write_json  # noqa: E402


def bidirectional_pairs(rows: list[dict]) -> list[tuple[str, str, str, str]]:
    """(src_lang, tgt_lang, src_text, tgt_text) for ar->ru and ru->ar of every row."""
    out = []
    for r in rows:
        if r["ar"].strip() and r["ru"].strip():
            out.append(("ar", "ru", r["ar"], r["ru"]))
            out.append(("ru", "ar", r["ru"], r["ar"]))
    return out


def encode(tok, pairs, max_len):
    feats = []
    for s, t, src, tgt in pairs:
        tok.src_lang, tok.tgt_lang = LANGS[s], LANGS[t]
        e = tok(src, text_target=tgt, truncation=True, max_length=max_len)
        feats.append((e["input_ids"], e["labels"]))
    return feats


def length_grouped_batches(feats, batch_size, rng, pool=50):
    """Shuffle, then sort inside pools of `pool` batches by length so a batch holds similar lengths
    (little padding), and shuffle the batch order. Every example appears exactly once per epoch."""
    order = list(range(len(feats)))
    rng.shuffle(order)
    batches = []
    for p in range(0, len(order), batch_size * pool):
        part = sorted(order[p:p + batch_size * pool], key=lambda k: len(feats[k][0]) + len(feats[k][1]))
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(batch, pad_id, torch):
    li = max(len(x) for x, _ in batch)
    ll = max(len(y) for _, y in batch)
    ids = torch.full((len(batch), li), pad_id)
    att = torch.zeros((len(batch), li), dtype=torch.long)
    lab = torch.full((len(batch), ll), -100)
    for k, (x, y) in enumerate(batch):
        ids[k, :len(x)] = torch.tensor(x)
        att[k, :len(x)] = 1
        lab[k, :len(y)] = torch.tensor(y)
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "lora_domain")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=300, help="optimizer steps between dev evals")
    ap.add_argument("--patience", type=int, default=3, help="dev evals without improvement before stopping")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-gpu-frac", type=float, default=0.6)
    a = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(SEED)
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and a.max_gpu_frac:
        torch.cuda.set_per_process_memory_fraction(a.max_gpu_frac)
    amp = dev == "cuda" and torch.cuda.is_bf16_supported()

    tok = AutoTokenizer.from_pretrained(a.model)
    train = encode(tok, bidirectional_pairs(read_jsonl(DATA / "domain_train.jsonl")), a.max_len)
    devset = encode(tok, bidirectional_pairs(read_jsonl(DATA / "domain_dev.jsonl")), a.max_len)
    print(f"train examples={len(train)}  dev examples={len(devset)}  device={dev}  bf16={amp}")

    # Frozen base in bf16 (1.2 GB instead of 2.4 GB); PEFT keeps the LoRA weights in fp32.
    base = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.bfloat16 if amp else torch.float32)
    cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                     target_modules=["q_proj", "k_proj", "v_proj", "out_proj"])
    model = get_peft_model(base, cfg).to(dev)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} / {n_all:,} ({100 * n_train / n_all:.2f}%)")

    steps_per_epoch = math.ceil(len(train) / (a.micro_batch * a.grad_accum))
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, min(a.warmup, total // 10 or 1), total)

    dev_sorted = sorted(devset, key=lambda f: len(f[1]))  # 256k vocab: padding makes logits huge

    def dev_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            for i in range(0, len(dev_sorted), a.micro_batch):
                b = {k: v.to(dev) for k, v in
                     collate(dev_sorted[i:i + a.micro_batch], tok.pad_token_id, torch).items()}
                ntok = (b["labels"] != -100).sum().item()
                tot += model(**b).loss.item() * ntok
                n += ntok
        model.train()
        return tot / n

    history, best, bad, step = [], dev_loss(), 0, 0
    history.append({"step": 0, "dev_loss": round(best, 4)})
    print(f"step 0  dev_loss={best:.4f}")
    model.save_pretrained(a.out)
    t0, run_loss, stop = time.perf_counter(), [], False
    model.train()
    while step < total and not stop:
        for chunk in length_grouped_batches(train, a.micro_batch * a.grad_accum, random):
            for j in range(0, len(chunk), a.micro_batch):
                b = {k: v.to(dev) for k, v in
                     collate([train[x] for x in chunk[j:j + a.micro_batch]], tok.pad_token_id, torch).items()}
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                    loss = model(**b).loss / math.ceil(len(chunk) / a.micro_batch)
                loss.backward()
                run_loss.append(loss.item() * math.ceil(len(chunk) / a.micro_batch))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                el = time.perf_counter() - t0
                print(f"step {step}/{total}  train_loss={sum(run_loss) / len(run_loss):.4f}  "
                      f"{el / step:.2f}s/step  eta={(total - step) * el / step / 60:.0f}min", flush=True)
                run_loss = []
            if step % a.eval_every == 0 or step == total:
                dl = dev_loss()
                history.append({"step": step, "dev_loss": round(dl, 4),
                                "elapsed_min": round((time.perf_counter() - t0) / 60, 1)})
                if dl < best - 1e-4:
                    best, bad = dl, 0
                    model.save_pretrained(a.out)
                    print(f"step {step}  dev_loss={dl:.4f}  (best, saved)", flush=True)
                else:
                    bad += 1
                    print(f"step {step}  dev_loss={dl:.4f}  (no improvement {bad}/{a.patience})", flush=True)
                    if bad >= a.patience:
                        stop = True
                        break
            if step >= total:
                break

    info = {"created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "base_model": a.model,
            "adapter_dir": str(a.out.relative_to(ROOT)) if a.out.is_relative_to(ROOT) else str(a.out),
            "train_data": "data/domain_train.jsonl (both directions)", "early_stop_on": "data/domain_dev.jsonl loss",
            "lora": {"r": a.r, "alpha": a.alpha, "dropout": a.dropout,
                     "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"]},
            "trainable_params": n_train, "total_params": n_all, "lr": a.lr,
            "effective_batch": a.micro_batch * a.grad_accum, "max_len": a.max_len, "bf16_autocast": amp,
            "seed": SEED, "steps_done": step, "planned_steps": total, "best_dev_loss": round(best, 4),
            "train_minutes": round((time.perf_counter() - t0) / 60, 1),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if dev == "cuda" else None,
            "history": history}
    (a.out / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if a.max_steps is None:
        write_json(ROOT / "outputs" / "model_runs" / f"lora_train_{info['created_utc']}.json", info)
    print(f"done: best dev_loss={best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
