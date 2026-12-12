# Shahem Hasunoglu — 2409015433 — @ShahemHassoun

Role: Arabic bilingual lead; native Arabic side of the diagnostic suite, Arabic human evaluation (`ru->ar`), and the final presentation deck.

## Native Arabic diagnostic suite
* Wrote the Arabic side of all 23 locked pairs in `data/diagnostic_suite.jsonl` / `docs/diagnostic_sheet.tsv` (46 items): `ar` sentences, `context_ar` for the ambiguity rows, and the `required_ar` / `forbidden_ar` markers. The sentences are natural MSA built from the `[TAG]` glosses, not translated from English, so the FLORES+ translationese effect cannot leak into the suite.
* Covered every category in the blueprint:
  * polarity flips (`pol01`–`pol05`);
  * role swaps (`role01`–`role05`);
  * masculine/feminine gender traps (`gen01`–`gen05`: doctor, engineer, student, journalist, minister);
  * cross-script entities (`الخوارزمي` / `ابن سينا`, `جدة` / `الشارقة`, `نوفوسيبيرسك` / `يكاترينبورغ`);
  * the six ambiguity pairs with and without context (`العين`, `المغرب`, `السلم`, plus the Arabic readings of `ключ`, `замок`, `лук`).
* Designed the Arabic markers around Arabic morphology. Markers are whole tokens, so they list the clitic forms (`للبلدية`, `بالمريض`, `بنوفوسيبيرسك`). The role swaps that Arabic marks only by word order (`role03`, `role05`) use `re:` order markers, e.g. `re:سائق.{0,30}طالب`.
* Tested the markers against correct and deliberately wrong translations (masculine instead of feminine, swapped roles, misspelled cities, `أفيسينا` instead of `ابن سينا`) before handing the sheet over. Then ran `scripts/csv_to_diagnostic_jsonl.py` locally: 0 errors, 0 warnings.
* After the first diagnostic run, reviewed the two Arabic markers İbrahim questioned:
  * `role04`: loosened to accept the plural `بالمرضى` / `للمرضى`. The role was right; only the number was wrong.
  * `role02`: kept strict. `قدمت دعوى قضائية إلى الوزارة` submits a claim *to* the ministry and does not say it is being sued.

## Arabic human evaluation (`outputs/evals/human_eval_ar.jsonl`)
* Annotated all 50 `ru->ar` `flores_devtest` items from Tuğra's blind worksheet, without system names, judging the two Arabic outputs against the Arabic FLORES+ text. Each item got a verdict (`A` / `B` / `Tie` / `Review`).
* Tagged 35 error spans in the losing output with `error_type` and `severity` (8 major, 27 minor). Notes include:
  * the pivot's role inversion (`flores_devtest_0764`, the bears approaching you);
  * the direct system turning Javanese into Japanese (`0841`);
  * Latin-script leakage of Auckland place names from the English hop (`0776`).
* Result: `nllb_direct` 18, `nllb_pivot` 17, `Tie` 12, `Review` 3. Converted with `scripts/worksheet_to_human_jsonl.py` and validated with `scripts.validate human`; merged in `shahem/human-eval-ar`.
* These annotations feed the `ru->ar` Human–Judge κ in `outputs/evals/kappa_summary.json` and the span-level error tables in `docs/error_analysis.md`.

## Presentation
* Built the 5-slide story deck (problem and data, main results and direction asymmetry, the 3-round judge council, error analysis with pivot traces, takeaways and the reproducible diagnostic test), with every number taken from `docs/models_report.md`, `outputs/evals/judge_summary.md`, `outputs/evals/diagnostics_summary.md` and `docs/error_analysis.md`.
