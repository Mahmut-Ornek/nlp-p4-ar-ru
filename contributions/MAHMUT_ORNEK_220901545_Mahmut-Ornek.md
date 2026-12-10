# Mahmut Ornek — 220901545 — @Mahmut-Ornek

Role: coordinator; repository scaffold, data pipelines & integrity checks; automatic metrics, diagnostic runner, and final error analysis.

## Coordination
* Created the repository (`nlp-p4-ar-ru`), folder layout, `.gitignore`, `CONTRACTS.md`, CI workflow, and initial `README.md`; added all teammates as collaborators and registered the `Arabic ↔ Russian` pair, datasets, and evaluation criteria on the shared course Project 4 tracker.
* Designed the shared task roadmap and contract schemas (`src/common/schemas.py`, `scripts/validate.py`) so model inference, the 3-judge council, human annotations, and evaluation scripts interoperated cleanly across branches.
* Prepared the color-coded 24-pair diagnostic authoring blueprint (`en_gloss` with explicit gender/role/polarity/ambiguity tags) so the Arabic and Russian native speakers aligned semantically without word-for-word English translationese, and locked the final suite at 46 items / 23 pairs (`pol04` omitted to avoid negation-scope ambiguity).
* Reviewed, locally tested (`pytest` + `scripts.validate` + FLORES+ leak audit), and merged all team pull requests (`tugra/jev-judge`, `ibrahim/nllb-inference`, `ibrahim/lora-bonus`, `tugra/judge-runs`, `ibrahim/models-report-official`, `ibrahim/human-eval-ru`, `ibrahim/diagnostic-suite`, `shahem/human-eval-ar`, `tugra/gemini-and-diagnostics`).

## Data & Reproducibility
* Implemented and ran the reproducible data pipeline: `src/data/export_flores.py` (pinned OLDI `flores_plus` revision, 997 `dev` + 1,012 `devtest`), `src/data/build_domain.py` (UNPC v1.0 `ar-ru` filtering, MinHash FLORES+ leak quarantine, near-duplicate grouping across 468 → 218 groups, and zero-leakage `domain_train/dev/test` splits of 17,485 / 1,016 / 991 rows), and `src/data/make_manifest.py` (`data/manifest.json` with exact counts and SHA-256 hashes verified byte-for-byte across teammates).
* Fixed `src/data/make_manifest.py` in `mahmut/fix-manifest-check` to add a strict read-only `--check` mode (verifying SHA-256 and row counts without modifying `data/manifest.json`, exiting 1 on missing/mismatched/corrupted files) plus 6 unit tests in `tests/test_make_manifest.py`.
* Enforced FLORES+ licence compliance across the repo (gitignored raw `data/*.jsonl`, `judge_raw/`, `human_sheets/`, and `error_analysis_candidates.json`; enforced `--hide-flores-text` in committed reports).

## Evaluation, Diagnostics & Error Analysis
* Implemented the Step 2 evaluation and diagnostic suite (`mahmut/step2-diagnostics-error-analysis` + `tests/test_step2.py`):
  * `src/eval/run_auto_metrics.py`: Corpus BLEU (`13a` and `flores200`/spBLEU), chrF++, paired bootstrap 95% CIs and significance tests, degenerate-output detection (`outputs/evals/failure_table.md`), and per-segment scoring (`outputs/evals/segment_scores.jsonl`).
  * `src/eval/run_diagnostics.py` and `scripts/csv_to_diagnostic_jsonl.py`: Target-side marker scoring, minimal-pair accuracy, clear-case comparison (chrF++ vs. 3 judges), and ambiguity `Review` abstention tables (`outputs/evals/diagnostics_summary.md/.json`, `diagnostics_items.jsonl`, `diagnostics_judge_items.jsonl`).
  * `src/eval/error_analysis.py`: Automated candidate mining for direction asymmetry, human span-level error breakdown, fluent failures, good paraphrases, and pivot-loss cases (`docs/error_analysis.md`).
* Ran the final evaluation pass (`mahmut/final-evals`) across all 16,342 prediction segments (`nllb_direct`, `nllb_pivot`, `nllb_lora`, and greedy ablations), all 3 judges (`jev-1.14.0`, `gemini-3.5-flash-lite`, `Qwen2.5-7B-Instruct`), and both native human evaluation files (`human_eval_ar.jsonl`, `human_eval_ru.jsonl`).
* Authored the full commentary in `docs/error_analysis.md`, including hop-by-hop `pivot_en` error traces (`role02_ministry_sues`, `gen03_fem`, `gen01_fem`, `ent03_yekaterinburg`, `flores_devtest_0396`, `flores_devtest_0174`), the 3-judge council majority vote, and per-direction human calibration (`Agrees/decided`, `Coverage`, `Correct/all`, and Cohen's κ).
