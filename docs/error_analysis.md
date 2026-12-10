# Error analysis

Auto-generated blocks are rebuilt by `python -m src.eval.error_analysis`; write commentary
OUTSIDE the AUTO markers. Rubric: week 11 slide 22 (source evidence, candidate problem,
error type, severity; major = changes who did what, when, or whether it happened).

## Inputs used
<!-- AUTO:BEGIN inputs -->
- `segment_scores.jsonl`: 16342 rows
- `predictions`: 16342 rows
- `judge files`: ['judge_council_gemini.jsonl', 'judge_council_qwen.jsonl', 'judge_jev.jsonl']
- `human files`: ['human_eval_ar.jsonl', 'human_eval_ru.jsonl']
- `diagnostics_items.jsonl`: 240 rows
- `auto_metrics.json`: yes
- `metric-vs-judge/human disagreements found`: 383
<!-- AUTO:END inputs -->

## 1. Direction asymmetry (does reversing the direction change the winner?)
<!-- AUTO:BEGIN asymmetry -->
**diagnostic**

| system | ar->ru chrF++ [95% CI] | ru->ar chrF++ [95% CI] | ar->ru BLEU | ru->ar BLEU |
|---|---|---|---|---|
| nllb_direct | 56.73 [50.98, 62.46] | 52.71 [47.88, 57.80] | 23.69 | 20.85 |
| nllb_lora | 53.34 [47.70, 59.60] | 53.58 [45.53, 61.37] | 20.44 | 18.06 |
| nllb_pivot | 53.05 [47.86, 57.87] | 55.61 [50.75, 60.23] | 18.74 | 23.39 |

ar->ru: nllb_direct − nllb_pivot = +3.67 chrF++ (95% CI [-0.563, 8.24], p = 0.0539)

ru->ar: nllb_direct − nllb_pivot = -2.90 chrF++ (95% CI [-7.635, 2.019], p = 0.1109)

chrF++ winner per direction: {'ar->ru': 'nllb_direct', 'ru->ar': 'nllb_pivot'} → **winner flips** when the direction is reversed.

**domain_test**

| system | ar->ru chrF++ [95% CI] | ru->ar chrF++ [95% CI] | ar->ru BLEU | ru->ar BLEU |
|---|---|---|---|---|
| nllb_direct | 46.49 [45.75, 47.26] | 36.65 [36.10, 37.15] | 19.51 | 7.66 |
| nllb_lora | 49.53 [48.78, 50.34] | 40.71 [40.04, 41.40] | 22.47 | 12.86 |
| nllb_pivot | 47.76 [47.01, 48.53] | 37.73 [37.11, 38.30] | 21.16 | 8.70 |

ar->ru: nllb_direct − nllb_pivot = -1.27 chrF++ (95% CI [-1.734, -0.759], p = 0.001)

ru->ar: nllb_direct − nllb_pivot = -1.08 chrF++ (95% CI [-1.455, -0.716], p = 0.001)

chrF++ winner per direction: {'ar->ru': 'nllb_pivot', 'ru->ar': 'nllb_pivot'} → **same winner** when the direction is reversed.

**flores_devtest**

| system | ar->ru chrF++ [95% CI] | ru->ar chrF++ [95% CI] | ar->ru BLEU | ru->ar BLEU |
|---|---|---|---|---|
| nllb_direct | 45.10 [44.32, 45.94] | 41.31 [40.53, 42.00] | 19.69 | 13.44 |
| nllb_direct_greedy | 43.69 [42.90, 44.47] | 39.61 [38.87, 40.33] | 18.45 | 12.12 |
| nllb_lora | 44.72 [43.89, 45.50] | 39.94 [39.20, 40.64] | 19.09 | 11.39 |
| nllb_pivot | 45.37 [44.55, 46.26] | 41.77 [40.95, 42.52] | 20.25 | 13.67 |
| nllb_pivot_greedy | 43.66 [42.79, 44.52] | 40.43 [39.65, 41.24] | 18.45 | 12.76 |

ar->ru: nllb_direct − nllb_pivot = -0.27 chrF++ (95% CI [-0.81, 0.245], p = 0.1299)

ru->ar: nllb_direct − nllb_pivot = -0.46 chrF++ (95% CI [-0.958, 0.013], p = 0.037)

chrF++ winner per direction: {'ar->ru': 'nllb_pivot', 'ru->ar': 'nllb_pivot'} → **same winner** when the direction is reversed.


**Judge (reliable verdicts only)**

| judge | direction | records | nllb_direct | nllb_pivot | unreliable_or_tie |
|---|---|---|---|---|---|
| gemini:gemini-3.5-flash-lite (flores_devtest) | ar->ru | 150 | 30 | 40 | 80 |
| gemini:gemini-3.5-flash-lite (flores_devtest) | ru->ar | 150 | 38 | 52 | 60 |
| gemini:gemini-3.5-flash-lite (diagnostic) | ar->ru | 46 | 8 | 3 | 35 |
| gemini:gemini-3.5-flash-lite (diagnostic) | ru->ar | 46 | 8 | 11 | 27 |
| qwen:Qwen/Qwen2.5-7B-Instruct (flores_devtest) | ar->ru | 150 | 18 | 13 | 119 |
| qwen:Qwen/Qwen2.5-7B-Instruct (flores_devtest) | ru->ar | 150 | 20 | 14 | 116 |
| qwen:Qwen/Qwen2.5-7B-Instruct (diagnostic) | ar->ru | 46 | 6 | 2 | 38 |
| qwen:Qwen/Qwen2.5-7B-Instruct (diagnostic) | ru->ar | 46 | 6 | 5 | 35 |
| jev:jev-1.14.0 (flores_devtest) | ar->ru | 200 | 40 | 54 | 106 |
| jev:jev-1.14.0 (flores_devtest) | ru->ar | 200 | 38 | 52 | 110 |
| jev:jev-1.14.0 (diagnostic) | ar->ru | 46 | 8 | 2 | 36 |
| jev:jev-1.14.0 (diagnostic) | ru->ar | 46 | 10 | 13 | 23 |

**Diagnostic pass rate**

- ar->ru: nllb_direct 26/37 (70%), nllb_pivot 27/37 (73%), nllb_lora 26/37 (70%)
- ru->ar: nllb_direct 27/37 (73%), nllb_pivot 27/37 (73%), nllb_lora 28/37 (76%)

**Human verdicts**

- ru->ar: nllb_direct 18, nllb_pivot 17, Review 3, Tie 12
- ar->ru: nllb_pivot 22, Tie 18, nllb_direct 10
<!-- AUTO:END asymmetry -->

_Commentary:_
- **Surface metrics vs. true statistical significance:** On `flores_devtest` ($n=1012$), `nllb_pivot` edges out `nllb_direct` numerically in both directions, yet the gap is **not statistically meaningful** (`ar->ru` chrF++ diff = $-0.27$, 95% CI $[-0.81, +0.25]$, $p=0.130$; `ru->ar` chrF++ diff = $-0.46$, 95% CI $[-0.96, +0.01]$ crosses zero) despite costing **1.6–1.9x** more inference latency. Only on in-domain UNPC (`domain_test`, $n=991$) does base `nllb_pivot` beat `nllb_direct` significantly ($+1.27$ / $+1.08$ chrF++, $p=0.001$) — and our lightweight **direct LoRA adapter** (`nllb_lora`, 0.76% trainable parameters) beats `nllb_pivot` on every metric in both directions (`ar->ru` $+1.77$ chrF++, `ru->ar` $+2.98$ chrF++, $p=0.001$).
- **Winner flips by benchmark origin and direction:** Removing FLORES+'s English-origin translationese reverses the route preference. On the native-authored `diagnostic` suite (`ar->ru`), `nllb_direct` flips ahead of `nllb_pivot` in automatic metrics ($+3.67$ chrF++, $+4.96$ BLEU-13a) AND **unanimously across all three judges** (reliable verdicts: Jev `8–2`, Gemini `8–3`, Qwen `6–2`; 3-judge majority vote `8–3`), whereas `ru->ar` diagnostic verdicts lean slightly Pivot (Jev `10–13`, Gemini `8–11`). Similarly, human evaluations show strong directional asymmetry: in `ar->ru` (reference-based Russian evaluation), Pivot leads `22–10` (`18` ties: `14` both-wrong, `4` both-correct), whereas in `ru->ar` (Arabic native speaker), Direct and Pivot are effectively tied (`18–17`, exact binomial $p=1.00$).
- **Morphology & tokenizer distortion (`ru->ar`):** Translating into morphologically rich Arabic exposes why raw word-level BLEU is only a floor: on `domain_test` `ru->ar`, `nllb_direct` scores `7.66` under `bleu_13a` versus `22.38` under `bleu_flores200` (spBLEU) — a **2.92x jump** driven by Arabic proclitics (`ال`, `و`, `ب`, `ل`). Out-of-domain LoRA forgetting on `flores_devtest` is also **3.6x steeper** into Arabic (`-1.37` chrF++ vs. `-0.38` into Russian).

## 2. Span-level errors by type and severity (human annotations)
<!-- AUTO:BEGIN errors -->
| error_type | major | minor | total |
|---|---|---|---|
| mistranslation | 5 | 12 | 17 |
| fluency | 0 | 10 | 10 |
| entity_drift | 1 | 3 | 4 |
| omission | 1 | 1 | 2 |
| wrong_script_or_copy | 0 | 1 | 1 |
| role_swap | 1 | 0 | 1 |

By direction and losing system (major/minor):

| error_type | ru->ar|nllb_direct | ru->ar|nllb_pivot |
|---|---|---|
| entity_drift | 1/3 | 0/0 |
| fluency | 0/4 | 0/6 |
| mistranslation | 2/7 | 3/5 |
| omission | 0/0 | 1/1 |
| role_swap | 0/0 | 1/0 |
| wrong_script_or_copy | 0/0 | 0/1 |

Examples (span in the losing output):

- **omission** (major) ru->ar nllb_pivot `flores_devtest_0196`: “[missing] وقال بيبر في بيان” — A drops 'Bieber said in a statement' (who is speaking). Both drop the age sentence.
- **omission** (minor) ru->ar nllb_pivot `flores_devtest_0513`: “[missing] التربية” — B drops 'upbringing' (التربية); A keeps all three.
- **mistranslation** (major) ru->ar nllb_direct `flores_devtest_0297`: “أدى مارتي إلى حلف” — A is garbled ('led to swearing'); B reads naturally and keeps 'nine members'. Both misspell the name.
- **mistranslation** (major) ru->ar nllb_pivot `flores_devtest_0444`: “تعقب المياه الدولية” — B says Britain 'tracked' the waters; the mines are lost. A keeps the mines.
- **fluency** (minor) ru->ar nllb_pivot `flores_devtest_0215`: “ظل منتج تنفيذي” — A has a grammar slip (should be منتجاً تنفيذياً). Same meaning otherwise.
- **fluency** (minor) ru->ar nllb_pivot `flores_devtest_0137`: “توقف الفيضانات” — Both drop 'sediments'; B also has a gender error (توقف instead of توقفت).
- **entity_drift** (major) ru->ar nllb_direct `flores_devtest_0841`: “المأكولات اليابانية” — B turns Javanese cuisine into JAPANESE cuisine and has garbled phrases. A is mostly correct.
- **entity_drift** (minor) ru->ar nllb_direct `flores_devtest_0700`: “القومور والميوت” — B garbles Comoros and Mayotte; A has جزر كوموروس ومايوت.
- **wrong_script_or_copy** (minor) ru->ar nllb_pivot `flores_devtest_0776`: “Mission Bay و St. Helier's ... Wythemath” — A leaves names in English letters (and Wythemath is wrong); B writes them all in Arabic.
- **role_swap** (major) ru->ar nllb_pivot `flores_devtest_0764`: “تحذر من اقتراب الدببة والذئاب” — B flips it: the park warns about bears APPROACHING (instead of you approaching them), and says 'yards per meter'.
<!-- AUTO:END errors -->

_Commentary:_
- **Scope note:** Span-level `error_type` / `severity` tags (35 tagged spans: **8 major [22.9%]**, **27 minor [77.1%]**) were annotated on `human_eval_ar.jsonl` (`ru->ar`, Shahem); `human_eval_ru.jsonl` (`ar->ru`, İbrahim) recorded pairwise verdicts and qualitative notes without structured span tags (noting 14/50 ties where both outputs were wrong).
- **Different failure profiles for Direct vs. Pivot (`ru->ar`):** Although total losing counts are nearly identical (`nllb_direct`: 17 errors [3 major, 14 minor]; `nllb_pivot`: 18 errors [5 major, 13 minor]), the **types** of errors diverge sharply:
  - **`nllb_pivot` causes more major meaning/structure failures (5 major vs. 3):** All omissions (`flores_devtest_0196`, `0513`), the role inversion (`flores_devtest_0764`, flipping who approaches bears/wolves), and Latin-script leakage (`flores_devtest_0776`, leaving `Mission Bay` / `St. Helier's` untransliterated from the English hop) occur in `nllb_pivot`.
  - **`nllb_direct` is more vulnerable to cross-script entity drift (4/4 entity_drift errors):** Without English orthographic scaffolding, direct Cyrillic→Arabic transliteration turns *Javanese* into *Japanese* (`flores_devtest_0841`, major) and garbles *Comoros/Mayotte* (`flores_devtest_0700`).

## 3. Fluent failures (high BLEU/chrF++, but wrong)
<!-- AUTO:BEGIN fluent -->
**ru->ar · nllb_pivot · `gen03_fem`** — score 5.729 — evidence: diagnostic_fail, judge_loss x3

| | text | chrF++ |
|---|---|---|
| source | Студентка заняла первое место на конкурсе по математике. | |
| reference | فازت الطالبة بالمركز الأول في مسابقة الرياضيات. | |
| English hop | The student took first place in the mathematics competition. | |
| nllb_pivot | حصل الطالب على المركز الأول في مسابقة الرياضيات. | 72.86 |

**ru->ar · nllb_direct · `flores_devtest_0509`** — score 5.535 — evidence: human_major:mistranslation, judge_loss x2

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| nllb_direct | القفز ليس طريقة تعليمية، بل هو شكل من أشكال المساعدة لأولئك الذين يعانون من تجربة تعليمية جديدة، مثل استخدام برنامج كمبيوتر جديد أو بدء مشروع جديد. | 53.51 |

**ar->ru · nllb_direct · `flores_devtest_0207`** — score 5.13 — evidence: human_loss, judge_loss x3

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| nllb_direct | Институт правосудия и демократии Гаити указал на независимые исследования, предполагающие, что Непальская миротворческая группировка ООН внезапно привезла боле… | 40.28 |

**ar->ru · nllb_direct · `flores_devtest_0174`** — score 4.702 — evidence: human_loss, judge_loss x2

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| nllb_direct | Один из наблюдателей описал город Бишкек как грязный в состоянии "потери контроля", где банды людей бродили по улицам и грабили магазины потребительских товаро… | 43.32 |

**ar->ru · nllb_direct · `ent02_jeddah`** — score 4.679 — evidence: diagnostic_fail, judge_loss x2

| | text | chrF++ |
|---|---|---|
| source | وصل وفد تجاري جوا من جدة لحضور المنتدى الإقليمي. | |
| reference | Торговая делегация прилетела из Джидды на региональный форум. | |
| nllb_direct | Воздушная коммерческая делегация из Гедды прибыла на региональный форум. | 54.24 |

<!-- AUTO:END fluent -->

_Pick one for slide 4 and explain the error in one sentence:_
- **Slide 4 pick (`gen03_fem`, `ru->ar`, `nllb_pivot`, chrF++ = 72.86):** The Russian source specifies a female student (`Студентка`), but English Hop 1 erases grammatical gender (`"The student"`), causing Hop 2 to output fluent masculine Arabic (`الطالب`) that still earns **72.86 chrF++** because the remaining tokens match the reference — yet loses **3–0** across the judge council and fails the diagnostic gender check.
- **Secondary hard-script pick (`ent02_jeddah`, `ar->ru`, `nllb_direct`, chrF++ = 54.24):** Direct Arabic→Russian produces fluent syntax (`54.24` chrF++) but mis-transliterates the city Jeddah (`جدة`) as `Гедды` instead of `Джидды`.

## 4. Good paraphrases (low BLEU/chrF++, but correct)
<!-- AUTO:BEGIN paraphrase -->
**ru->ar · nllb_pivot · `flores_devtest_0700`** — score 6.557 — evidence: human_win, judge_win x3

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| English hop | The Arabs also brought Islam to the region, especially in the Comoros and Mayotte. | |
| nllb_pivot | جلب العرب أيضا الإسلام إلى المنطقة، وخاصة في جزر كوموروس ومايوت. | 36.39 |

**ar->ru · nllb_pivot · `flores_devtest_0207`** — score 6.306 — evidence: human_win, judge_win x3

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| English hop | The Haitian Institute for Justice and Democracy cited independent studies suggesting that the UN's Nepalese peacekeeping force had unknowingly brought the dise… | |
| nllb_pivot | Институт правосудия и демократии Гаити цитирует независимые исследования, свидетельствующие о том, что Непальские миротворческие силы ООН неосознанно привезли … | 37.69 |

**ar->ru · nllb_direct · `flores_devtest_0506`** — score 6.223 — evidence: human_win, judge_win x3

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| nllb_direct | Другие утверждают, что их воспитывали животные, а другие говорят, что они жили в дикой природе в одиночку. | 39.43 |

**ru->ar · nllb_direct · `flores_devtest_0776`** — score 6.194 — evidence: human_win, judge_win x3

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| nllb_direct | في منطقة أوكلاند المركزية، حيث توجد في خليج وايتيمات ضواحي مشن باي والسنت هلييرز المميزة، توجد شواطئ تاماكي درايف. | 31.84 |

**ru->ar · nllb_pivot · `flores_devtest_0949`** — score 5.714 — evidence: human_win, judge_win x2

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| English hop | The Scotturb bus No. 403 makes regular flights to Sintra and makes a stop at Cape Rock. | |
| nllb_pivot | حافلة سكوترب رقم 403 تقوم بالرحلات العادية إلى سينترا وتوقف في كيب روك. | 28.6 |

<!-- AUTO:END paraphrase -->

_Pick one for slide 4:_
- **Slide 4 pick (`flores_devtest_0776`, `ru->ar`, `nllb_direct`, chrF++ = 31.84):** Despite scoring only **31.84 chrF++** due to valid lexical paraphrasing against the single FLORES+ reference, `nllb_direct` wins both the native Arabic human evaluation and all three judges (**3–0**) because it cleanly renders all Auckland place names into Arabic script (`مشن باي`, `السنت هلييرز`, `خليج وايتيمات`), whereas `nllb_pivot` leaks raw English strings (`Mission Bay و St. Helier's ... Wythemath`).
- **Paired contrast (`flores_devtest_0207`, `ar->ru`):** `nllb_pivot` scores lower chrF++ (`37.69`) than `nllb_direct` (`40.28`) yet wins unanimously (`human + 3/3 judges`) because Pivot preserves `"неосознанно"` (*unknowingly*) whereas Direct alters the meaning to `"внезапно"` (*suddenly*).

## 5. Pivot loss (direct right, English pivot wrong)
<!-- AUTO:BEGIN pivot -->
**ru->ar · direct vs pivot · `flores_devtest_0513`** — score 6.207 — evidence: human_prefers_direct, judge_prefers_direct, chrF++ gap 20.7

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| direct | لا ينبغي على الأطفال أن يكبروا في بيئة لا توفر فيها التربية والرعاية والتعليم، ولكنهم يكبرون. | 50.84 |
| pivot (English hop) | Children should not grow up in an environment where there is no nurturing, care and education, but they grow up. | |
| pivot | لا ينبغي أن يكبر الأطفال في بيئة لا توجد فيها رعاية أو تعليم، بل يكبرون. | 30.1 |

**ar->ru · direct vs pivot · `flores_devtest_0396`** — score 6.164 — evidence: human_prefers_direct, judge_prefers_direct, chrF++ gap 16.4

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| direct | Женщины готовили на дворе; магазины были просто открытыми крышами на улице. Камень использовался для строительства домов. | 54.93 |
| pivot (English hop) | The women were cooking in the yard; the shops were just open pools overlooking the street. The stone was used to build houses. | |
| pivot | Женщины готовили на дворе; магазины были просто открытыми бассейнами с видом на улицу. | 38.53 |

**ar->ru · direct vs pivot · `flores_devtest_0509`** — score 6.12 — evidence: human_prefers_direct, judge_prefers_direct, chrF++ gap 12.0

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| direct | Интерактивное обучение - это не способ обучения, а скорее способ оказать поддержку тем, кто переживает новый образовательный опыт, например, использование ново… | 50.58 |
| pivot (English hop) | Interactive learning is not a way to learn, but rather a way to help provide support for individuals who are going through a new educational experience, like u… | |
| pivot | Интерактивное обучение - это не способ обучения, а способ оказать поддержку тем, кто переживает новый образовательный опыт, например, используя новую компьютер… | 38.55 |

**ru->ar · direct vs pivot · `flores_devtest_0174`** — score 6.109 — evidence: human_prefers_direct, judge_prefers_direct, chrF++ gap 10.9

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| direct | ووصف أحد المراقبين البيشك بأنها تغرق في حالة من الفوضى، حيث ركضت مجموعات من الناس في الشوارع وسرقت المتاجر التي تحتوي على السلع الاستهلاكية. | 51.16 |
| pivot (English hop) | Bishkek was described by one observer as plunging into anarchy, as groups of people ran through the streets and robbed shops with consumer goods. | |
| pivot | وصف أحد المراقبين بيشكيك بأنها تسقط في الفوضى، حيث ركضت مجموعات من الناس في الشوارع وسرقت المتاجر بأسلحة استهلاكية. | 40.22 |

**ru->ar · direct vs pivot · `flores_devtest_0215`** — score 6.101 — evidence: human_prefers_direct, judge_prefers_direct, chrF++ gap 10.1

| | text | chrF++ |
|---|---|---|
| source | _[FLORES text hidden]_ | |
| reference | _[FLORES text hidden]_ | |
| direct | على الرغم من مغادرته البرنامج في عام 1993 ، إلا أنه ظل المنتج التنفيذي ومازال يحصل على عشرات الملايين من الدولارات في كل موسم. | 52.01 |
| pivot (English hop) | Despite leaving the show in 1993, he remained executive producer and still earned tens of millions of dollars each season. | |
| pivot | على الرغم من مغادرة البرنامج في عام 1993، ظل منتج تنفيذي ومازال يكسب عشرات الملايين من الدولارات كل موسم. | 41.94 |

<!-- AUTO:END pivot -->

_Pivot trace for slides (where in the English hop is the gender/name/meaning lost?):_
Saving `pivot_en` lets us pinpoint whether a pivot error enters in **Hop 1 (`src -> en`)** or **Hop 2 (`en -> tgt`)**:

1. **Hop 2 catastrophic meaning inversion — `role02_ministry_sues` (`ru->ar`, diagnostic showcase):**
   - **Source (RU):** `Министерство подало в суд на компанию из-за портового контракта.` (*The ministry sued the company over the port contract.*)
   - **Hop 1 (`pivot_en`, CORRECT):** `"The ministry sued the company over the port contract."`
   - **Hop 2 (`nllb_pivot`, MAJOR ERROR):** `دعمت الوزارة الشركة بسبب عقد الميناء` (*"The ministry **supported** the company because of the port contract"*) — reverses the action 180° in both `role02` rows.
   - **Direct (`nllb_direct`) / LoRA (`nllb_lora`):** Preserves `"filed a lawsuit"` (`قدمت دعوى قضائية على الشركة` / `رفعت الوزارة دعوى قضائية ضد الشركة`).
   - **Judge council:** Unanimous **3–0** for Direct across all three rounds (Jev `p(Direct)=1.00`, `meaning=0.95`, `pos_ok=True`; Gemini `pos_ok=True`; Qwen `pos_ok=True`).
2. **Hop 1 hallucination + Hop 2 omission — `flores_devtest_0396` (`ar->ru`, chrF++ gap `16.4`):**
   - **Hop 1 (`pivot_en`):** Mistranslates open-air stalls/roofs as `"open pools overlooking the street"`.
   - **Hop 2 (`nllb_pivot`):** Copies `"открытыми бассейнами"` (*open swimming pools*) AND drops the entire second sentence (`"The stone was used to build houses"`), which `nllb_direct` retains intact (`54.93` vs. `38.53`).
3. **Hop 2 prepositional/lexical distortion — `flores_devtest_0174` (`ru->ar`, chrF++ gap `10.9`):**
   - **Hop 1 (`pivot_en`, CORRECT):** `"...robbed shops with consumer goods."`
   - **Hop 2 (`nllb_pivot`, MAJOR ERROR):** Misparses `"with"` as an instrument and hallucinates `"بأسلحة استهلاكية"` (*"robbed shops **with consumer weapons**"*), whereas `nllb_direct` renders `"التي تحتوي على السلع الاستهلاكية"` (*containing consumer goods*).
4. **Hop 1 gender erasure AND shared English-centric bias — `gen03_fem` & `gen01_fem` (`gender_pivot_trap`):**
   - On `gen03_fem` (`ru->ar`), Hop 1 strips `"Студентка"` (female) to `"The student"`, causing `nllb_pivot` to output masculine `الطالب`.
   - Crucially, on `gen01_fem` (`الطبيبة` / `Врач ... пришла`), **all three systems (`direct`, `pivot`, `lora`)** collapse to masculine (`пришел` / `الطبيب`), and on `ent03_yekaterinburg` (`ar->ru`), the Arabic clitic preposition `بـ` in `بيكاترينبورغ` causes **all three** to fuse `ب` into the city name (`Пикатеринбургом` / `Picaterinburg` / `Бикатеринбургом`). This explains why minimal-pair accuracy on `gender_script_pivot` collapses to **12–38%** across every route: NLLB-200's English-centric training embeds pivot-like gender bias even in direct decoding.

## 6. Council majority vote & direction-wise calibration (Study Slide 41)

### 3-judge council majority vote (`gemini`, `jev`, `qwen`; `>=2/3` agreement, else `Review`)

| slice | n | view | `nllb_direct` | `nllb_pivot` | `Tie` | `Review` |
|---|---|---|---|---|---|---|
| `flores_devtest\|ar->ru` | 150 | round1 | 52 | 63 | 17 | 18 |
| `flores_devtest\|ar->ru` | 150 | final | 22 | 36 | 9 | 83 |
| `flores_devtest\|ru->ar` | 150 | round1 | 57 | 54 | 18 | 21 |
| `flores_devtest\|ru->ar` | 150 | final | 33 | 36 | 13 | 68 |
| `diagnostic\|ar->ru` | 46 | round1 | 12 | 6 | 23 | 5 |
| `diagnostic\|ar->ru` | 46 | final | **8** | **3** | 20 | 15 |
| `diagnostic\|ru->ar` | 46 | round1 | 10 | 19 | 15 | 2 |
| `diagnostic\|ru->ar` | 46 | final | 9 | 11 | 10 | 16 |

### Per-direction human calibration (`Agrees / decided`, `Coverage`, `Correct / all`, Cohen's $\kappa$; $n=50$ per direction)

| direction (human) | judge / view | Agrees / decided | Coverage | Correct / all | Cohen's $\kappa$ |
|---|---|---|---|---|---|
| `ar->ru` (İbrahim, ref-based) | Gemini R1 / final / R3 | 47.8% / 60.7% / 57.4% | 92% / 56% / 94% | 44.0% / 34.0% / 54.0% | 0.184 / 0.182 / **0.328** |
| `ar->ru` (İbrahim, ref-based) | Jev R1 / final / R3 | 50.0% / 60.7% / 54.1% | 84% / 56% / 74% | 42.0% / 34.0% / 40.0% | 0.180 / 0.175 / 0.198 |
| `ar->ru` (İbrahim, ref-based) | Qwen-7B R1 / final / R3 | 52.0% / 60.0% / 42.6% | 100% / 40% / 94% | 52.0% / 24.0% / 40.0% | 0.284 / 0.125 / 0.131 |
| `ar->ru` (İbrahim, ref-based) | **Council Maj (final)** | **70.0% (14/20)** | 40.0% | 28.0% (14/50) | 0.164 |
| `ru->ar` (Shahem, ref-based) | Gemini R1 / final / R3 | 58.0% / **69.7%** / 54.2% | 100% / 66% / 96% | 58.0% / 48.0% / 52.0% | **0.365** / 0.314 / 0.286 |
| `ru->ar` (Shahem, ref-based) | Jev R1 / final / R3 | 60.5% / 66.7% / 59.0% | 86% / 60% / 78% | 52.0% / 40.0% / 46.0% | 0.331 / 0.229 / 0.261 |
| `ru->ar` (Shahem, ref-based) | Qwen-7B R1 / final / R3 | 42.9% / 45.8% / 46.9% | 98% / 48% / 98% | 42.0% / 22.0% / 46.0% | 0.119 / 0.027 / 0.183 |
| `ru->ar` (Shahem, ref-based) | **Council Maj (final)** | **66.7% (18/27)** | 54.0% | 36.0% (18/50) | 0.190 |

- **Precision–coverage trade-off validated:** Filtering position-inconsistent items in Round 2 raises `Agrees / decided` by **+6.2 to +12.9 percentage points** across Jev and Gemini (and reaches **70.0%** for the 3-judge `final` majority vote on `ar->ru`), confirming that abstaining on unstable judgments reliably isolates higher-accuracy decisions.
- **Diagnostic clear cases & honest abstention limit:** On the 9 diagnostic clear cases where exactly one of Direct/Pivot passes, `chrF++` picks the right system only **6/9 (66.7%)** (`33%` on `ar->ru`), whereas **Jev** achieves **7/7 (100%) accuracy on decided items** in blind Round 1 (abstaining via `Review` on the remaining 2/9) and **9/9 (100%)** in Round 3 — at **$0.064** total for all 492 items. Conversely, on the 6 strictly uncontextualized lexical-ambiguity probes (`3 ar->ru`, `3 ru->ar`), **all three judges scored 0/6 on strict Round-1 `Review` abstention**, underscoring that automated judges still require human adjudication on genuinely ambiguous source sentences.
