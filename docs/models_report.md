# Models report: direct vs. pivot, decoding ablation, LoRA, hardware (İbrahim)

> **Preliminary scores.** The numbers below are quick corpus-level chrF++ and spBLEU (flores200 tokenizer) from sacrebleu 2.4.3, without confidence intervals. **The official numbers come from `outputs/evals/auto_metrics.json`** (Mahmut's `run_auto_metrics`, with 95% bootstrap CIs and significance tests). Cite those on the slides. Latency and hardware figures here are final.

All systems use `facebook/nllb-200-distilled-600M` and beam 4 unless marked greedy. Code and commands are in `src/models/README.md`.

## 1. Main results (chrF++ / spBLEU)

| test set | direction | direct | pivot (via English) | LoRA (bonus) |
|---|---|---|---|---|
| domain_test (UN, in-domain, n=991) | ar→ru | 46.5 / 25.8 | 47.8 / 27.7 | **49.5 / 29.1** |
| | ru→ar | 36.7 / 22.4 | 37.7 / 24.2 | **40.7 / 28.7** |
| flores_devtest (general, n=1012) | ar→ru | 45.1 / 25.7 | **45.4 / 26.8** | 44.7 / 25.1 |
| | ru→ar | 41.3 / 24.7 | **41.8 / 25.3** | 39.9 / 23.4 |

* **Pivot is slightly ahead of direct on automatic metrics everywhere**, by under 1 chrF++ on FLORES. This is expected: NLLB saw far more English-centric training data, and FLORES ar/ru were each translated from English (the translationese caveat). Automatic metrics can't show whether gender and names survived the English hop. The diagnostic suite and the judge test that.
* **LoRA gives +3.0 / +4.0 chrF++ in-domain** (ar→ru / ru→ar) over direct, and loses 0.4 / 1.4 on FLORES. This is the usual domain-adaptation trade-off.
* **Direction asymmetry:** ru→ar scores far lower than ar→ru in-domain (36.7 vs. 46.5 for direct), but the gap is small on FLORES. The UN Arabic references are harder to match.

## 2. Decoding ablation: greedy vs. beam 4 (flores_devtest)

| direction | system | greedy | beam 4 | Δ chrF++ | latency greedy → beam (ms/sent, batch 16) |
|---|---|---|---|---|---|
| ar→ru | direct | 43.7 / 24.0 | 45.1 / 25.7 | +1.4 | 75 → 182 |
| ar→ru | pivot | 43.7 / 24.7 | 45.4 / 26.8 | +1.7 | 166 → 299 |
| ru→ar | direct | 39.6 / 22.7 | 41.3 / 24.7 | +1.7 | 76 → 196 |
| ru→ar | pivot | 40.4 / 24.0 | 41.8 / 25.3 | +1.4 | 141 → 295 |

Beam 4 buys about 1.5 chrF++ for about 2.3× the decoding time. All main systems use beam 4.

## 3. Latency and hardware

**Hardware:** NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), Intel Core Ultra CPU (Family 6 Model 170), Windows 11, PyTorch 2.6.0 + CUDA 12.4, transformers 5.27.0, fp32 inference. PyTorch was capped at 60% of GPU memory so the laptop display stays responsive.

| setting | direct | pivot | pivot / direct |
|---|---|---|---|
| **single sentence** (batch 1, beam 4, 50 FLORES sentences), ar→ru | 855 ms | 1661 ms | 1.9× |
| **single sentence**, ru→ar | 935 ms | 1546 ms | 1.7× |
| batched (batch 16, beam 4, full flores_devtest), ar→ru | 182 ms | 299 ms | 1.6× |
| batched, domain_test (longer UN sentences), ar→ru | 246 ms | 402 ms | 1.6× |

* `latency_ms` in the prediction files is the batched figure: generate() time for a batch divided by the batch size, with both hops added for the pivot.
* At batch 1, time goes mostly to fixed per-step decoding overhead, not GPU compute, which is why batching is about 5× faster.
* **The pivot costs about 1.6–1.9× the time of direct**, because it runs two full translations.
* Wall time on this laptop: about 4–7 min per system × direction on flores_devtest (beam 4, batch 16). Peak GPU memory was 4.8 GB at the cap.

## 4. LoRA bonus

| | |
|---|---|
| adapter | LoRA r=16, α=32, dropout 0.05 on `q_proj, k_proj, v_proj, out_proj`; 4.7M trainable params (0.76% of 620M) |
| data | `domain_train` (17,485 UN pairs) used in **both directions** (34,970 examples), one adapter for ar→ru and ru→ar |
| training | 1 epoch (2,186 steps), effective batch 16, lr 2e-4, linear warm-up/decay, bf16 autocast, frozen bf16 base |
| early stopping | `domain_dev` loss every 300 steps, best checkpoint kept: **1.93 → 1.36** |
| never seen | `domain_test`, FLORES+ (dev and devtest) |
| cost | 37 min of training on the RTX 4070 Laptop GPU (peak 4.8 GB); adapter is 19 MB, kept locally in `checkpoints/lora_domain/` (gitignored) |

The full training curve is in `outputs/model_runs/lora_train_*.json`.
