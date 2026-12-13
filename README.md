# Arabic ↔ Russian Machine Translation: Direct vs. English Pivot

**COE025 Natural Language Processing · Project 4 (Machine Translation)**
Mahmut Örnek · İbrahim Aliyev · Tuğra Geler · Shahem Hasunoğlu · Ahmed Seleni

We translate between **Modern Standard Arabic** and **Russian**, two non-English languages with
different scripts and rich morphology, in **both directions**. For each direction we compare
translating **directly** (`ar → ru`) with going **through English** (`ar → en → ru`). We evaluate
the outputs with:

- automatic metrics, with bootstrap confidence intervals and p-values,
- a 3-round LLM-as-a-judge protocol run by a council of three judges,
- bilingual human checks,
- a native minimal-pair diagnostic suite that other groups can rerun.

---

## 1. The question and why it matters

**Who needs this pair?** Arabic–Russian translation is used in diplomatic and UN reporting,
international news agencies, and humanitarian and institutional notices. Large MT systems are
English-centric, so in practice these texts are often routed *through English*.

**Hypothesis: why an English pivot should hurt.**
1. **Gender is erased.** Arabic and Russian both mark gender on verbs, adjectives and professions
   (a female student is *طالبة* / *студентка*). English *"the student"* does not, so the second hop
   has to guess.
2. **Names drift across scripts.** Arabic → Latin → Cyrillic transliterates a name twice.
3. **Direction matters.** `ar → ru` and `ru → ar` are different tasks, and the winner can change
   when the direction is reversed.

**What we measured.** Does the pivot actually lose information? Do the automatic metrics notice?
Do LLM judges and humans agree with the metrics?

## 2. Results at a glance

**Automatic metrics.** chrF++ with 95% CI, from 1,000 paired bootstrap resamples. Full table,
including spBLEU, BLEU and the decoding ablation, in [`docs/models_report.md`](docs/models_report.md).

| test set | direction | direct | pivot (via English) | LoRA (bonus) |
|---|---|---|---|---|
| FLORES+ devtest (general, n=1012) | ar→ru | 45.10 [44.32, 45.94] | 45.37 [44.55, 46.26] | 44.72 [43.89, 45.50] |
| | ru→ar | 41.31 [40.53, 42.00] | 41.77 [40.95, 42.52] | 39.94 [39.20, 40.64] |
| UN domain test (n=991) | ar→ru | 46.49 [45.75, 47.26] | 47.76 [47.01, 48.53] | **49.53** [48.78, 50.34] |
| | ru→ar | 36.65 [36.10, 37.15] | 37.73 [37.11, 38.30] | **40.71** [40.04, 41.40] |

**Main findings**
* **On general text, direct and pivot are statistically tied** (pivot − direct = +0.27 chrF++,
  p = 0.13 on ar→ru; +0.46 on ru→ar, p = 0.037, CI touching 0). The pivot still costs **1.6–1.9× the
  latency**, because it runs two translations.
* **The pivot's gains are partly a reference artefact.** FLORES+ Arabic and Russian were each
  translated from an English original, so English-shaped output is favoured. On our **natively
  written** diagnostic suite, direct is ahead on ar→ru (+3.67 chrF++), and all three judges
  prefer it there.
* **Metrics miss meaning errors that judges catch.** On the diagnostic "clear cases" (exactly one
  of direct/pivot is correct), chrF++ picks the right output in only **6/9** cases. The Jev judge
  is right on **7/7** of the cases it decides in blind round 1 and on **9/9** with the reference
  revealed.
* **We saw the pivot lose information directly.**
  * Russian *Студентка* (female student) became English *"The student"* and then masculine Arabic
    *الطالب*. That output still scores 72.9 chrF++.
  * In `role02`, the second hop turned *"the ministry **sued** the company"* into *"the ministry
    **supported** the company"*.
* **Gender is hard for every route.** Minimal-pair accuracy on the gender/script-entity traps is
  only 12–38% for direct, pivot and LoRA alike. NLLB's English-centric training defaults to the
  masculine even when translating directly.
* **Direction changes the picture.**
  * ru→ar scores far lower than ar→ru in-domain.
  * BLEU-13a almost collapses into Arabic (7.66 vs. 22.38 spBLEU) because Arabic attaches
    prefixes to words.
  * The LoRA adapter's out-of-domain loss is 3.6× larger into Arabic.
* **Domain adaptation beats both routes in-domain.** A 4.7M-parameter LoRA adapter (0.76% of the
  model) gains +3.0 / +4.1 chrF++ over direct on UN text (p = 0.001), and loses some ground on
  FLORES.

The full analysis, with examples, error tables, direction asymmetry and judge calibration, is in
[`docs/error_analysis.md`](docs/error_analysis.md).

## 3. What we built

### Systems ([`src/models/`](src/models/README.md))
All systems use **`facebook/nllb-200-distilled-600M`**, so the route is the only difference.

| system | route |
|---|---|
| `nllb_direct` | `arb_Arab → rus_Cyrl` and back |
| `nllb_pivot` | `src → eng_Latn → tgt`; the English hop is saved as `pivot_en`, so each error can be traced to hop 1 or hop 2 |
| `nllb_lora` *(bonus)* | direct + LoRA adapter trained on UN Arabic–Russian data |
| `*_greedy` | decoding ablation: greedy vs. beam 4 |

### Data ([dataset card](docs/cards/dataset_card.md))
| set | size | use |
|---|---|---|
| FLORES+ `dev` | 997 | judge-prompt tuning and decoding choices only |
| FLORES+ `devtest` | 1,012 | final test, untouched until the end |
| UN Parallel Corpus ar–ru subset | 17,485 / 1,016 / 991 | LoRA train / dev / test, split by document group after near-duplicate merging, with a zero-overlap check |
| Diagnostic suite | 46 items = 23 minimal pairs | native Arabic/Russian stress test ([glosses](docs/diagnostic_glosses.md)) |

### Evaluation
* **Automatic metrics** ([`src/eval/`](src/eval)):
  * sacreBLEU (13a), spBLEU (flores200) and chrF++, with the full signatures recorded;
  * 1,000-sample paired bootstrap CIs and p-values;
  * a degenerate-output detector for copying, wrong script and repetition loops. A system with
    more than 20% failures would be left out of the rankings; none reached that.
* **3-round LLM judge** ([`docs/judge.md`](docs/judge.md)):
  1. blind comparison: system names hidden, verdict A / B / Tie / Review;
  2. the same comparison in a fresh session with A and B swapped, to detect position bias;
  3. the reference revealed, with conflicts flagged for human review.

  The judges form a council: **TypeSafe AI Jev**, **Gemini**, and **Qwen2.5-7B-Instruct** run
  locally. Agreement is reported as Cohen's κ for each pair of judges and Fleiss' κ for the
  council. In total, Jev judged 492 items for **$0.064**.
* **Human calibration:** 50 items per direction, A/B verdicts with error span, type and severity
  ([`outputs/evals/human_eval_*.jsonl`](outputs/evals)). Human–judge Cohen's κ is reported per
  direction. It ranges from 0.03 to 0.37 depending on the judge and round; Gemini and Jev are best
  at 0.18–0.37.
* **Diagnostic suite** ([`src/eval/run_diagnostics.py`](src/eval/run_diagnostics.py)):
  * polarity flips, role swaps, gender and script-entity traps, and ambiguity with and without
    context;
  * scored automatically with target-side markers;
  * it also tests whether the judges answer **Review** on ambiguous sentences.

## 4. Repository map

```
data/            manifest.json (SHA-256 of every data file), diagnostic_suite.jsonl
                 FLORES+/UN files are regenerated locally (gitignored, see §5)
src/data/        FLORES+ export, UN subset build, dedup + leakage check, manifest
src/models/      NLLB direct / pivot inference, LoRA training
src/eval/        metrics + bootstrap, degenerate filter, diagnostics runner, error-analysis miner
src/judge/       3-round judge protocol, Jev / Gemini / Qwen providers, kappa & reliability
scripts/         schema validator, diagnostic sheet → JSONL, human worksheet → JSONL, mock data
outputs/predictions/  every system output (no FLORES text inside)
outputs/evals/   auto_metrics.json, segment_scores, diagnostics_*, judge_*, human_eval_*, kappa_summary
outputs/model_runs/   hardware, runtime and training logs
docs/            models_report, judge, error_analysis, dataset card, diagnostic glosses & authoring guide
contributions/   one file per team member
tests/           48 unit tests, run on every pull request by CI
```
Every JSONL format is defined in [`CONTRACTS.md`](CONTRACTS.md) and checked with
`python -m scripts.validate`.

## 5. Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # add requirements-models.txt for GPU work
cp .env.example .env                                   # HF_TOKEN; judge API keys if re-running judges
python -m pytest -q                                    # 48 tests, no data or GPU needed
```

**Data.** FLORES+ is gated, and its terms forbid re-hosting the text, so it is **not in this
repo**. Accept the terms on Hugging Face (`openlanguagedata/flores_plus`), then:
```bash
python -m src.data.export_flores                       # FLORES+ dev / devtest
python -m src.data.build_domain --source unpc --scan 400000 --block 50 --target 20000
python -m src.data.make_manifest --check               # must print 5/5 OK (byte-identical to ours)
```

**Pipeline.**
| step | command |
|---|---|
| translate (GPU) | `python -m src.models.run_inference` (see [`src/models/README.md`](src/models/README.md); LoRA: `src/models/train_lora.py`) |
| automatic metrics | `python -m src.eval.run_auto_metrics` |
| judges | `python -m src.judge.run_judge --judge jev --item-set flores_devtest --n 200` (all options in [`docs/judge.md`](docs/judge.md)) |
| judge reliability / κ | `python -m src.judge.reliability` |
| diagnostics | `python -m src.eval.run_diagnostics` |
| error analysis | `python -m src.eval.error_analysis --hide-flores-text` |

**Without FLORES access:** `python -m scripts.make_mock_data --out /tmp/mock` generates synthetic
data, so the whole pipeline can be dry-run. Its numbers are meaningless.

**Running our diagnostic suite on your own system:** write your outputs in the prediction format
from [`CONTRACTS.md`](CONTRACTS.md) with `item_set: "diagnostic"`, then run
`python -m src.eval.run_diagnostics --pred your_file.jsonl`. To write new pairs, follow
[`docs/diagnostic_authoring.md`](docs/diagnostic_authoring.md).

**Hardware.**
* Translation and LoRA: NVIDIA RTX 4070 Laptop GPU (8 GB), PyTorch 2.6 + CUDA 12.4. Each
  system × direction takes about 4–7 minutes on devtest. LoRA training takes 37 minutes.
* Qwen judge: Colab T4, 4-bit.
* Detailed logs are in `outputs/model_runs/`.

## 6. Rules we followed
* `flores_dev` was used only to tune judge prompts and choose decoding settings.
* `flores_devtest` was used once per final system.
* The UN splits are grouped by document and checked for leakage against each other and against
  FLORES; 0 overlaps were found.
* No FLORES sentences are committed, and the error-analysis report hides FLORES text.
* API keys stay in `.env`, which is gitignored.

## 7. Limitations
* There is **one human annotator per direction**: İbrahim for ar→ru, Shahem for ru→ar. Their
  judgments use the target-language reference rather than full bilingual review. There is no
  human–human κ, and error-span tags exist only for ru→ar.
* **The judges are only moderately reliable.**
  * Position consistency is 41–72%, and human–judge κ is at most 0.37.
  * No judge answered Review on the context-free ambiguity probes in blind round 1, so genuine
    ambiguity still needs a human.
  * The "Review" rates in `judge_summary.md` are higher because they count the final verdict:
    position-inconsistent items there become Review.
* **The data is limited.**
  * The UN subset uses pseudo-documents (50-line blocks), because the Hugging Face release has no
    document ids.
  * FLORES references are translated from English (the translationese caveat above).
  * The diagnostic suite is small: 23 pairs, so each percentage rests on few items.

## 8. Team
| member | role |
|---|---|
| **Mahmut Örnek** | coordinator; repository and contracts, data pipeline and integrity checks, automatic metrics, diagnostics runner, error analysis, PR review |
| **İbrahim Aliyev** | NLLB direct/pivot inference, decoding ablation, latency/hardware, LoRA bonus, Russian diagnostic side, ar→ru human evaluation |
| **Tuğra Geler** | 3-round judge engine, Jev + council integration, prompt tuning on dev, reliability and κ |
| **Shahem Hasunoğlu** | Arabic diagnostic side, ru→ar human evaluation with error spans, presentation |
| **Ahmed Seleni** | dataset card, diagnostic glosses, documentation |

Details are in [`contributions/`](contributions/).
