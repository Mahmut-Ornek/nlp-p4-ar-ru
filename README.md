# Arabic ↔ Russian MT: direct vs English pivot (COE025 P4)

Arabic (MSA) ↔ Russian, both directions. We compare NLLB-200 direct translation with an English
pivot, evaluate with sacreBLEU/chrF++ plus bootstrap CIs, a 3-round LLM judge and bilingual humans,
and include a diagnostic suite another group can rerun. File formats are in [CONTRACTS.md](CONTRACTS.md).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # + requirements-models.txt for GPU work
cp .env.example .env                                   # fill HF_TOKEN (never commit .env)
```
**FLORES+ is gated.** Each member has to log in to Hugging Face and accept the terms at
huggingface.co/datasets/openlanguagedata/flores_plus. The terms also forbid re-hosting the text
where crawlers can reach it, so `data/*.jsonl` is gitignored and **nobody commits FLORES
sentences**, including inside prediction files. Everyone regenerates the data locally and compares
sha256 hashes with `data/manifest.json`.

## Pipeline (run in this order)
| Step | Command | Output |
|---|---|---|
| 1 FLORES+ | `python -m src.data.export_flores` | `data/flores_{dev,devtest}.jsonl` |
| 2 Domain | `python -m src.data.build_domain --source unpc --scan 400000 --target 20000` | `data/domain_{train,dev,test}.jsonl` |
| 3 Manifest | `python -m src.data.make_manifest` | `data/manifest.json` (committed) |
| 4 Predictions | İbrahim, `src/models/` | `outputs/predictions/*.jsonl` |
| 5 Auto metrics | `python -m src.eval.run_auto_metrics` | `outputs/evals/auto_metrics.json`, `segment_scores.jsonl`, `failure_table.md` |
| 6 Diagnostics | `python -m scripts.csv_to_diagnostic_jsonl docs/diagnostic_sheet.tsv` then `python -m src.eval.run_diagnostics` | `data/diagnostic_suite.jsonl`, `outputs/evals/diagnostics_summary.{json,md}` |
| 7 Error analysis | `python -m src.eval.error_analysis --hide-flores-text` | `docs/error_analysis.md` (AUTO blocks), `outputs/evals/error_analysis_candidates.json` |
| QA | `python -m scripts.validate prediction outputs/predictions/*.jsonl` and `python -m pytest -q` | exit code 0 |

Dry run without FLORES access (synthetic data, meaningless numbers):
```bash
python -m scripts.make_mock_data --out /tmp/mock
python -m src.data.export_flores --local-dir /tmp/mock/flores_snapshot
python -m src.data.build_domain --source jsonl --path /tmp/mock/domain.jsonl
python -m scripts.csv_to_diagnostic_jsonl /tmp/mock/diagnostic_sheet.tsv
cp /tmp/mock/predictions/*.jsonl outputs/predictions/ && cp /tmp/mock/evals/*.jsonl outputs/evals/
python -m src.eval.run_auto_metrics && python -m src.eval.run_diagnostics && python -m src.eval.error_analysis --doc /tmp/mock/ea.md
```
Delete the mock files afterwards: `rm -r data/*.jsonl data/_stats outputs/predictions/*.jsonl outputs/evals/*`.
Remember to `git checkout docs/` if you ran the error analysis without `--doc`.

## Data usage rules
* `flores_dev`: prompt tuning, decoding choices and judge calibration only.
* `flores_devtest`: final test. Each final system is run on it once. Never choose prompts or
  settings by looking at devtest scores.
* `domain_*`: LoRA bonus only. Splits are made by document group, and duplicates across documents
  are merged into one group before splitting.

## Ownership
| Path | Owner |
|---|---|
| `src/data`, `src/eval`, `src/common`, `scripts/`, `docs/error_analysis.md` | Mahmut |
| `src/models`, `outputs/predictions` | İbrahim |
| `src/judge`, `outputs/evals/judge_*`, `kappa_summary.json` | Tuğra |
| `outputs/evals/human_eval_*` | Shahem (ar), İbrahim (ru) |
| `docs/cards/` | Ahmed Seleni |
| `presentation/` | Shahem |

Workflow: branch `<name>/<task>`, then a PR into `main`. CI runs the tests; Mahmut reviews and merges.
