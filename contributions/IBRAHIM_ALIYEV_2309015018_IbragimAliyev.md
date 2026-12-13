# Ibrahim Aliyev — 2309015018 — @IbragimAliyev

Role: MT systems owner. NLLB-200 direct vs. English-pivot inference, decoding ablation and latency/hardware log, the LoRA domain-adaptation bonus, the Russian side of the diagnostic suite, the Russian human evaluation (`ar->ru`), and presenting the final talk.

## Setup
* Provided the TypeSafe AI Jev API key for the judge, set up FLORES+ access and the local data, and checked the regenerated files against the SHA-256 hashes in `data/manifest.json`.
* Found that `make_manifest --check` rewrote `data/manifest.json` instead of only checking it. Restored the file and reported the bug, which Mahmut then fixed in `mahmut/fix-manifest-check`.

## NLLB inference: direct vs. English pivot (`src/models/`, `outputs/predictions/`)
* `src/models/nllb.py`: an `NLLBTranslator` wrapper for `facebook/nllb-200-distilled-600M`:
  * forced target-language BOS and beam 4 / greedy decoding;
  * batched generation with CUDA-synchronised per-sentence latency;
  * a GPU memory cap (`--max-gpu-frac`) so a 8 GB laptop GPU stays usable;
  * out-of-memory recovery that halves the batch and retries.
* `src/models/run_inference.py`: one CLI for every system, direction and item set.
  * The pivot runs `src -> en -> tgt`. It stores the English hop in `pivot_en` and sums both hops' latency.
  * Context is prepended for the `ambiguity_with_context` items.
  * Every record is validated against the `Prediction` contract. Records never contain FLORES source or reference text.
  * A run log (GPU, CUDA/PyTorch versions, wall time, peak VRAM) goes to `outputs/model_runs/`.
* Produced and validated all predictions in both directions:
  * `nllb_direct` / `nllb_pivot` on `flores_devtest` (1,012), `domain_test` (991) and `diagnostic` (46);
  * the greedy ablation `nllb_direct_greedy` / `nllb_pivot_greedy` on `flores_devtest`;
  * `nllb_lora` on all three sets.
* Model-free unit tests in `tests/test_models.py` cover routing, file naming, context handling, the contract and LoRA batching, using a fake translator because CI has no GPU.

## Decoding ablation, latency and hardware (`docs/models_report.md`)
* Beam 4 vs. greedy on `flores_devtest`: beam gains a significant +1.3 to +1.7 chrF++ (p = 0.001) for about 2.3× the decoding time.
* Latency on an RTX 4070 Laptop GPU, fp32, beam 4:
  * one sentence takes 855 ms direct vs. 1,661 ms pivot (ar->ru), and 935 vs. 1,546 ms (ru->ar);
  * batched (batch 16) it takes 182 vs. 299 ms per sentence.
  * Overall the pivot costs 1.6–1.9× the time of direct.
* After the merges, reran `run_auto_metrics` locally and reproduced Mahmut's official numbers exactly. Rewrote `docs/models_report.md` with all scores, 95% CIs and paired p-values. Corrected my earlier preliminary claim: on FLORES the pivot's lead over direct is **not significant** (ar->ru +0.27 chrF++, p = 0.13). The pivot only wins significantly in-domain.

## LoRA bonus (`src/models/train_lora.py`)
* Trained one LoRA adapter for both directions on `domain_train` (17,485 UN pairs used as ar->ru and ru->ar), with early stopping on `domain_dev` loss. `domain_test` and FLORES+ were never seen in training.
  * Setup: r = 16, α = 32, `q/k/v/out_proj`; 4.7M trainable parameters (0.76%); frozen bf16 base with bf16 autocast.
  * Memory: length-grouped micro-batches with gradient accumulation, to fit the 8 GB GPU.
  * Training took 37 min; dev loss went from 1.93 to 1.36. The adapter is 19 MB.
* Result: the LoRA system beats both direct and pivot in-domain on every metric in both directions. Over direct it gains +3.04 chrF++ (ar->ru) and +4.06 (ru->ar), p = 0.001. On FLORES it loses −0.38 / −1.37, the expected domain trade-off.

## Native Russian diagnostic side and suite build
* Russian side of all pairs in `docs/diagnostic_sheet.tsv`: the `ru` sentences, `context_ru`, and the `required_ru` / `forbidden_ru` markers. The first draft was made with AI assistance; I checked and corrected it as a native Russian speaker.
* Converted the combined sheet (Shahem's Arabic plus my Russian) into `data/diagnostic_suite.jsonl` (46 items / 23 pairs; `pol04` left out by team decision) and ran the `_diag` predictions for direct, pivot and LoRA.
* After the first `run_diagnostics` pass, loosened three Russian markers that rejected correct paraphrases (`role02` «в отношении компании», `role03` «учащегося», `role04` «связался с пациентом»). Flagged two Arabic markers to Shahem (`role02`, `role04`).
* Merged in `ibrahim/diagnostic-suite`.

## Russian human evaluation (`outputs/evals/human_eval_ru.jsonl`)
* I don't read Arabic, so I evaluated `ar->ru` only, with reference-based judging: 50 blind A/B items from Tuğra's worksheet. I compared the two Russian outputs against the Russian FLORES+ reference as a native speaker, with notes on errors such as wrong words, dropped clauses and garbled names.
* Result: `nllb_pivot` 22, `nllb_direct` 10, `Tie` 18 (14 both wrong, 4 both correct). These labels feed the `ar->ru` Human–Judge κ in `kappa_summary.json`.
* Wrote `scripts/worksheet_to_human_jsonl.py`, which converts a filled worksheet plus its template into validated `HumanRecord` JSONL. Shahem also used it for `human_eval_ar.jsonl`.

## Presentation
* Presented the final talk.

## Merged pull requests
`ibrahim/nllb-inference`, `ibrahim/lora-bonus`, `ibrahim/human-eval-ru`, `ibrahim/models-report-official`, `ibrahim/diagnostic-suite`.

## Tools
Code and reports were written with the help of an AI coding assistant (Claude Code). I ran all GPU jobs and checked the results. The human-evaluation verdicts are entirely my own.
