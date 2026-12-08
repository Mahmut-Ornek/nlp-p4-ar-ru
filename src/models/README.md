# src/models — NLLB direct vs. English pivot (owner: İbrahim)

All systems use the same base model, `facebook/nllb-200-distilled-600M`, so the only difference is the route.

| system | route | decoding |
|---|---|---|
| `nllb_direct` | `arb_Arab → rus_Cyrl` (or reverse) | beam 4 |
| `nllb_pivot` | `src → eng_Latn → tgt`; the English hop is stored in `pivot_en` | beam 4, both hops |
| `nllb_direct_greedy`, `nllb_pivot_greedy` | same routes (decoding ablation, `flores_devtest` only) | greedy |
| `nllb_lora` | direct + LoRA adapter (bonus) | beam 4 |

```bash
python -m src.models.run_inference                                   # beam4, all item sets
python -m src.models.run_inference --item-sets flores_devtest --decoding greedy
python -m scripts.validate prediction outputs/predictions/*.jsonl
```

**Output files:** `outputs/predictions/{system}_{src}_{tgt}{suffix}.jsonl`. The suffix is empty for `flores_devtest`, `_domain` for `domain_test` and `_diag` for `diagnostic`. There is one file per system × direction × item set. FLORES source and reference text is never written to these files.

**Latency (`latency_ms`):** this is the CUDA-synchronised `generate()` wall time for a batch divided by the batch size. For pivot systems it is both hops added together. Model loading and warm-up are excluded. Committed runs use **batch size 16**. At batch size 1 the time is dominated by fixed per-step decoding overhead: about 1.4 s per sentence, against about 0.25 s at batch 16 on an RTX 4070 Laptop GPU. The relative cost of direct vs. pivot is the comparison that matters. `--batch-size 1` measures true single-sentence latency.

**Run logs:** `outputs/model_runs/run_*.json` record the GPU, CUDA and library versions, the batch size, the wall time for each file, and mean and median latency.
