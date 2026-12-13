# Dataset Card — COE025 P4: Arabic (MSA) ↔ Russian MT

**Author:** Ahmed Seleni · **Repo:** `Mahmut-Ornek/nlp-p4-ar-ru` · **Source of truth:** `data/manifest.json` (commit `fd75f42`, seed `20261207`, built 2026-12-07)

This card documents every dataset used in the project, who it is for, how it was split, and how to check that your local copy is identical to ours.

## 1. Purpose and audience

We compare **direct** Arabic ↔ Russian translation against an **English pivot** (`ar → en → ru`, `ru → en → ar`), in both directions. The intended readers of the output are diplomatic and UN-style reporting, international news and institutional notices between Arabic-speaking and Russian-speaking communities. Neither side is English.

## 2. Language varieties

| Code | Variety | NLLB / FLORES code |
|---|---|---|
| `ar` | Modern Standard Arabic (MSA) | `arb_Arab` |
| `ru` | Standard Russian | `rus_Cyrl` |
| `en` | English, used **only** as the pivot and as a gloss language | `eng_Latn` |

Dialectal Arabic is out of scope. Arabic is right-to-left and Russian is Cyrillic, so the pivot path also crosses three scripts (Arabic → Latin → Cyrillic).

## 3. Datasets

### 3.1 FLORES+ (general-domain evaluation)

| Field | Value |
|---|---|
| Name / source | `openlanguagedata/flores_plus` on Hugging Face |
| Pinned hub revision | `286d1e920e5ad8cf3a5bbbb5baac111d13d082de` |
| Version in rows | 1.0 |
| Genre | Wikinews, Wikijunior, Wikivoyage (general encyclopedic / news / travel text) |
| Origin | English source articles professionally translated into each language. Arabic and Russian were **each translated independently from English** |
| Access | **Gated.** Accept the terms on Hugging Face and use a Read token |

| Split | Rows | Documents | Use |
|---|---|---|---|
| `flores_dev` | 997 | 281 | Prompt tuning, decoding choices, judge calibration **only** |
| `flores_devtest` | 1,012 | 281 | Final held-out test. Each final system is run on it once |

`dev` and `devtest` have 0 exact overlap. IDs are split-prefixed (`flores_dev_0001`, `flores_devtest_0001`).

**Translationese caveat.** Because both the Arabic and the Russian reference were translated from English, the Russian reference's gender and wording choices follow the English original, not the Arabic. This can nudge BLEU/chrF++ slightly toward the English pivot even when a direct system keeps the Arabic gender faithfully. That is why the diagnostic suite (section 5) is written natively.

### 3.2 UN Parallel Corpus ar–ru (in-domain data for the LoRA bonus)

| Field | Value |
|---|---|
| Name / source | `Helsinki-NLP/un_pc`, `ar-ru` pair (first 400,000 rows scanned) |
| Genre | United Nations official documents and reports (formal diplomatic register) |
| Use | LoRA fine-tuning only (train / early stopping / in-domain test) |

**Pseudo-documents.** The corpus has no real document IDs, so we group every **50 consecutive lines** into one pseudo-document (`doc_id_kind = pseudo_contiguous_block`, ids like `unpc_blk000123`). This is disclosed here and in the manifest because splitting by sentence would leak neighbouring text across splits.

**Cleaning pipeline** (thresholds from the manifest):

| Step | Rule | Rows dropped |
|---|---|---|
| Length | each side 10–400 characters | 37,410 |
| Length ratio | `ar/ru` length ratio within 1/2.5 … 2.5 | 3,500 |
| Script | each side at least 80% in its own script | 15,938 |
| Sampling | keep **whole** pseudo-documents until ~20,000 rows | → 20,006 rows |
| Exact duplicates | duplicate pairs removed | 514 |

| Split | Rows | Documents | Groups | Use |
|---|---|---|---|---|
| `domain_train` | 17,485 | 423 | 175 | LoRA training only |
| `domain_dev` | 1,016 | 23 | 21 | LoRA early stopping |
| `domain_test` | 991 | 22 | 22 | In-domain held-out test |

## 4. Leakage quarantine

* **FLORES+ leak filter:** every UN sentence is checked against FLORES `dev` and `devtest` **before** splitting (mandatory; `build_domain` refuses to run if the FLORES files are missing). Result: **0 sentences quarantined**.
* **Duplicate grouping:** exact and near-duplicate sentences are linked (1,275 exact, 1,137 near, 1,748 cross-document links), and linked documents are merged into one group (468 documents → 218 groups). Splits are made by **group**, never by sentence.
* **Cross-split check:** `train|dev`, `train|test` and `dev|test` all show **0 exact overlaps, 0 near overlaps and 0 shared document ids**. `leakage_check_passed: true`.
* **Usage rules:** `flores_devtest` is never used to choose prompts or settings. `domain_*` is used for the LoRA bonus only.

## 5. Diagnostic suite (committed, no FLORES text)

`data/diagnostic_suite.jsonl`: 46 items = 23 minimal pairs, written natively in Arabic (Shahem) and Russian (İbrahim), **not** translated from English. Categories: polarity flip (8), role swap (10), gender pivot trap (10), script entity (6), ambiguity without context (6), ambiguity with context (6). Every row and its English gloss is listed in [`diagnostic_glosses.md`](../diagnostic_glosses.md).

## 6. SHA-256 verification policy

FLORES+ cannot be re-hosted on GitHub, so `data/flores_*.jsonl` and `data/domain_*.jsonl` are in `.gitignore`. Each member regenerates them locally and must get **byte-identical** files:

```bash
python -m src.data.export_flores
python -m src.data.build_domain --source unpc --scan 400000 --target 20000
python -m src.data.make_manifest --check     # must pass before you run anything else
```

Expected hashes (from `data/manifest.json`):

| File | SHA-256 |
|---|---|
| `flores_dev.jsonl` | `afa50c196a57c51903eed188e65fa21c29db576aab5144c4d910bbca29e7052f` |
| `flores_devtest.jsonl` | `86ba750f63dfa0bcf6f9549e6927df46d553f692ed5fc6c025fd6d61b4e28c9b` |
| `domain_train.jsonl` | `762bdcf23fd19ea4837773436a6ee76878dc14dfc926d80a3fbbdaec1f0c7547` |
| `domain_dev.jsonl` | `25641fa60613c1959c4d75021c453a0fdf66487c100b13b4d3ee3646da0e3cfb` |
| `domain_test.jsonl` | `b620a38ee8c2707e7fa00310385ffce5b2068f9773b185172d776c667fa52d88` |

If a hash differs, do not run models on that file. Re-run the export with the same `datasets` version (5.2.0) and report the mismatch.

**Committed prediction files** under `outputs/predictions/` omit FLORES `source` and `reference` text for the same license reason.

## 7. Known limitations

* UN text is formal and English-originated, so it favours the English pivot more than everyday text would.
* Pseudo-document grouping is an approximation of real document boundaries.
* The diagnostic suite is small (23 pairs). It is meant to expose specific failures, not to estimate overall quality.
* Only MSA is covered, and only two directions of one language pair.
