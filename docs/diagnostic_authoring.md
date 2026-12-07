# Writing the diagnostic suite (Shahem: Arabic · İbrahim: Russian)

Goal: 40–50 rows (about 20–25 minimal pairs) that another group can rerun. **Write the Arabic and
Russian natively, aligned with each other.** Don't translate them from English: the English
pivot is exactly the thing we are testing.

## Workflow
1. Import `docs/diagnostic_authoring_template.tsv` into Google Sheets (File → Import → TSV).
2. Add your rows under the `EXAMPLE_` rows. The converter skips `EXAMPLE_` rows, so you can keep
   them as a reference.
3. Export as TSV (File → Download → .tsv). CSV works too.
4. `python -m scripts.csv_to_diagnostic_jsonl my_sheet.tsv`. Fix any `ERROR` lines. Read the
   `WARN` lines.
5. Open a PR with `data/diagnostic_suite.jsonl` **and** the sheet export, saved as
   `docs/diagnostic_sheet.tsv`. The suite contains no FLORES text, so it can be committed.

## One row = one variant. Rows with the same `pair_id` form a minimal pair.
| column | what to write |
|---|---|
| `pair_id` | `pol01`, `role03`, `gen02`, `ent01`, `amb04` … (letters, digits, `_`, `-`) |
| `variant` | short label: `positive`/`negative`, `fem`/`masc`, `no_context`/`with_context` |
| `category` | `polarity_flip`, `role_swap`, `gender_pivot_trap`, `script_entity`, `ambiguity_no_context`, `ambiguity_with_context` |
| `ar`, `ru` | the sentence in both languages (each is both a source and a reference) |
| `en_gloss` | literal English gloss, for slides and for other groups |
| `context_ar`, `context_ru` | only for `ambiguity_with_context`: the disambiguating previous sentence |
| `expected` | one English sentence: what a correct translation must preserve |
| `required_*` / `forbidden_*` | target-side markers, separated by `\|` (see below) |
| `author`, `note` | free text; not exported to the JSONL |

## Markers: what makes a row machine-checkable
A translation **into** Russian passes if it contains at least one `required_ru` alternative and
none of the `forbidden_ru` ones. `required_ar` / `forbidden_ar` work the same way for translations
into Arabic.
* Matching is on whole words, case-insensitive. Arabic diacritics are ignored, alef forms are
  unified, a leading و/ف is stripped, and ё is read as е.
* Forms are **not** generated for you, so list them: `пришла|вернулась`, `родник|родника`.
* `re:` gives a regex, e.g. `re:пришл(а|ась)`.
* The converter checks that each row's own text passes its markers, and warns if the twin's text
  also passes them.
* If you only fill markers for one side (e.g. only `*_ru`), the pair is tested **only in that
  direction**. Use this for ambiguities that exist in only one language (عين, ключ).
* A pair with no markers is still scored. The output passes if it is closer, in chrF++, to its own
  reference than to its twin's.

## Recipes
* **polarity_flip**: positive vs negative. Negative row: `required_ru = не|нет|ни`,
  `required_ar = لا|لم|لن|ليس|ليست`. Positive row: put the same lists in `forbidden_*`.
* **role_swap**: swap who does what to whom (the museum lent / borrowed example). Mark the
  recipient through Russian case (`муниципалитету` vs `музею`) or the Arabic لـ prefix
  (`للبلدية` vs `للمتحف`).
* **gender_pivot_trap**: one word that English leaves gender-neutral (doctor, student, teacher,
  minister), with gender shown by agreement. Mark the agreeing verb or adjective
  (`пришла` vs `пришел`; `الطبيبة` vs `الطبيب`).
* **script_entity**: a person or place name that gets distorted Arabic → Latin → Cyrillic.
  Markers = the accepted spellings (`Мухаммед|Мухаммад`). Both variants can use different names.
* **ambiguity**: the same sentence twice. The `no_context` row has no markers (the judge should
  answer Review). The `with_context` row adds `context_*` and markers for the sense the context
  selects.

The runner folds these into the 4 reporting groups: `polarity_flip`, `role_swap`,
`gender_script_pivot` (gender + entity) and `ambiguity_review`.
