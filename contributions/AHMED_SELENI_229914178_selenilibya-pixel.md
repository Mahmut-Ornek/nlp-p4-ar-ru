# Ahmed Seleni — 229914178 — @selenilibya-pixel

Role: dataset documentation, diagnostic suite English glosses, and repository documentation hygiene.

## Dataset Card & Reproducibility Documentation
* `docs/cards/dataset_card.md`: Authored and finalized the project dataset card covering all three data sources (`FLORES+` `dev`/`devtest`, `UNPC v1.0` `ar-ru` domain splits, and the native 46-item / 23-pair diagnostic suite).
* Documented language varieties and scripts (`arb_Arab`, `rus_Cyrl`, `eng_Latn`), FLORES+ CC BY-SA 4.0 gated-access licence compliance and translationese caveats, UNPC pseudo-document filtering and leakage-check counts (400,000 scanned → 19,492 deduplicated rows across 218 non-overlapping groups), intended use, limitations, and citations.
* Recorded exact SHA-256 integrity hashes for all five locally regenerated datasets (`data/manifest.json`) and the locked committed `data/diagnostic_suite.jsonl`, along with step-by-step reproduction and `--check` verification commands.

## Diagnostic Suite Reference Guide
* `docs/diagnostic_glosses.md`: Compiled the complete English gloss and reference guide for all 46 items / 23 minimal pairs from `docs/diagnostic_sheet.tsv` (`polarity_flip`, `role_swap`, `gender_pivot_trap`, `script_entity`, and Arabic/Russian `ambiguity_no_context` / `ambiguity_with_context`), allowing non-Arabic and non-Russian readers to inspect every diagnostic sentence, context block, expected behavior, and automatic marker rule.

## Contribution Tracking
* `contributions/AHMED_SELENI_229914178_selenilibya-pixel.md`: Documented personal deliverables and verified placement inside the repository directory structure (`docs/cards/`, `docs/`, and `contributions/`) via pull request.
