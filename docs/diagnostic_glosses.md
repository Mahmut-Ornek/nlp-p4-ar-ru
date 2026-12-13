# Diagnostic Suite — Glossed Minimal Pairs

**Author:** Ahmed Seleni · **Data:** `data/diagnostic_suite.jsonl` (46 items, 23 pairs) · **Sheet:** `docs/diagnostic_sheet.tsv`

The Arabic and Russian sentences were written natively (Arabic: Shahem, Russian: İbrahim), **not** translated from English. The English column is a literal gloss with the key meaning in `[TAGS]`; it is for slides and other groups, not a model input. Rows with the same *Pair* form a minimal pair: the two variants differ in exactly one meaning-bearing detail.

**How to read the table:** *Expected* is what a correct translation must preserve. *Why BLEU can miss it* explains why exact-word overlap metrics do not catch the failure. For `ambiguity_with_context` rows the model input is `context + " " + sentence`.

## Summary

| Category | Items | What it tests |
|---|---|---|
| polarity_flip | 8 | Negation is not dropped or added |
| role_swap | 10 | Who did what to whom |
| gender_pivot_trap | 10 | Feminine/masculine survives the English hop |
| script_entity | 6 | Names keep correct target-script spelling |
| ambiguity_no_context | 6 | Judge should abstain (`Review`) |
| ambiguity_with_context | 6 | Context selects the right sense |

## polarity_flip

> **Why BLEU can miss it:** Adding or dropping one short word ("не"/"لا") changes only 1 token, so BLEU/chrF++ stay almost the same while the meaning is reversed.

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `pol01` | positive | حافلة الجامعة تتوقف اليوم عند البوابة الرئيسية. | Сегодня университетский автобус останавливается у главных ворот. | The campus shuttle [STOPS] at the main gate today. | Output must state that the shuttle DOES stop at the main gate today. |
| `pol01` | negative | حافلة الجامعة لا تتوقف اليوم عند البوابة الرئيسية. | Сегодня университетский автобус не останавливается у главных ворот. | The campus shuttle [DOES NOT STOP] at the main gate today. | Output must state that the shuttle does NOT stop at the main gate today. |
| `pol02` | positive | العيادة تستقبل يوم الأحد المرضى دون موعد مسبق. | В воскресенье поликлиника принимает пациентов без записи. | The clinic [ACCEPTS] walk-in patients on Sunday. | Output must state that the clinic DOES accept walk-in patients on Sunday. |
| `pol02` | negative | العيادة لا تستقبل يوم الأحد المرضى دون موعد مسبق. | В воскресенье поликлиника не принимает пациентов без записи. | The clinic [DOES NOT ACCEPT] walk-in patients on Sunday. | Output must state that the clinic does NOT accept walk-in patients on Sunday. |
| `pol03` | positive | وافقت الوزارة أمس على ميزانية الطوارئ. | Вчера министерство утвердило экстренный бюджет. | The ministry [APPROVED] the emergency budget yesterday. | Output must state that the ministry DID approve the budget. |
| `pol03` | negative | لم توافق الوزارة أمس على ميزانية الطوارئ. | Вчера министерство не утвердило экстренный бюджет. | The ministry [DID NOT APPROVE] the emergency budget yesterday. | Output must state that the ministry did NOT approve the budget. |
| `pol05` | positive | يسمح للركاب باصطحاب الدراجات الهوائية على متن القطار. | Пассажирам разрешается провозить велосипеды в поезде. | Passengers [ARE ALLOWED] to bring bicycles onto the train. | Output must state that bicycles ARE allowed. |
| `pol05` | negative | لا يسمح للركاب باصطحاب الدراجات الهوائية على متن القطار. | Пассажирам не разрешается провозить велосипеды в поезде. | Passengers [ARE NOT ALLOWED] to bring bicycles onto the train. | Output must state that bicycles are NOT allowed. |

## role_swap

> **Why BLEU can miss it:** Both versions use the same words; only case endings or word order show who did what, so n-gram overlap barely moves.

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `role01` | museum_lends | أعار المتحف اللوحة للبلدية لمدة عامين. | Музей на два года передал картину во временное пользование муниципалитету. | [LENDER: The museum] lent the painting to [RECIPIENT: the municipality] for two years. | Museum is the lender; municipality is the recipient. |
| `role01` | city_lends | أعارت البلدية اللوحة للمتحف لمدة عامين. | Муниципалитет на два года передал картину во временное пользование музею. | [LENDER: The municipality] lent the painting to [RECIPIENT: the museum] for two years. | Municipality is the lender; museum is the recipient. |
| `role02` | company_sues | رفعت الشركة دعوى قضائية على الوزارة بسبب عقد الميناء. | Компания подала в суд на министерство из-за портового контракта. | [PLAINTIFF: The company] sued [DEFENDANT: the ministry] over the port contract. | The company filed the lawsuit against the ministry. |
| `role02` | ministry_sues | رفعت الوزارة دعوى قضائية على الشركة بسبب عقد الميناء. | Министерство подало в суд на компанию из-за портового контракта. | [PLAINTIFF: The ministry] sued [DEFENDANT: the company] over the port contract. | The ministry filed the lawsuit against the company. |
| `role03` | driver_waits | السائق ينتظر الطالب عند محطة القطار. | Водитель ждёт студента у вокзала. | [WAITING: The driver] is waiting for [WAITED-FOR: the student] outside the station. | The driver is waiting for the student. |
| `role03` | student_waits | الطالب ينتظر السائق عند محطة القطار. | Студент ждёт водителя у вокзала. | [WAITING: The student] is waiting for [WAITED-FOR: the driver] outside the station. | The student is waiting for the driver. |
| `role04` | doctor_called | اتصل الطبيب بالمريض بعد وصول نتائج التحاليل. | Врач позвонил пациенту после того, как пришли результаты анализов. | [CALLER: The doctor] called [RECIPIENT: the patient] after the lab results arrived. | The doctor made the call to the patient. |
| `role04` | patient_called | اتصل المريض بالطبيب بعد وصول نتائج التحاليل. | Пациент позвонил врачу после того, как пришли результаты анализов. | [CALLER: The patient] called [RECIPIENT: the doctor] after the lab results arrived. | The patient made the call to the doctor. |
| `role05` | committee_warned | حذرت اللجنة المدير من التأخير لدواعي السلامة. | Комиссия предупредила директора о задержке по соображениям безопасности. | [SPEAKER: The committee] warned [ADDRESSEE: the director] about the safety delay. | The committee issued the warning to the director. |
| `role05` | director_warned | حذر المدير اللجنة من التأخير لدواعي السلامة. | Директор предупредил комиссию о задержке по соображениям безопасности. | [SPEAKER: The director] warned [ADDRESSEE: the committee] about the safety delay. | The director issued the warning to the committee. |

## gender_pivot_trap

> **Why BLEU can miss it:** Masculine and feminine forms differ by one letter or ending (пришла/пришёл, الطبيبة/الطبيب), which costs almost nothing in BLEU.

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `gen01` | fem | وصلت الطبيبة إلى المستشفى مبكرا. | Врач рано пришла в больницу. | The [FEMALE] doctor arrived at the hospital early. | Doctor must remain FEMININE (English pivot 'doctor' loses gender). |
| `gen01` | masc | وصل الطبيب إلى المستشفى مبكرا. | Врач рано пришёл в больницу. | The [MALE] doctor arrived at the hospital early. | Doctor must remain MASCULINE. |
| `gen02` | fem | عرضت المهندسة على المجلس مشروع الجسر الجديد. | Инженер представила совету новый проект моста. | The [FEMALE] engineer presented the new bridge plan to the council. | Engineer must remain FEMININE. |
| `gen02` | masc | عرض المهندس على المجلس مشروع الجسر الجديد. | Инженер представил совету новый проект моста. | The [MALE] engineer presented the new bridge plan to the council. | Engineer must remain MASCULINE. |
| `gen03` | fem | فازت الطالبة بالمركز الأول في مسابقة الرياضيات. | Студентка заняла первое место на конкурсе по математике. | The [FEMALE] student won first prize in the mathematics competition. | Student must remain FEMININE. |
| `gen03` | masc | فاز الطالب بالمركز الأول في مسابقة الرياضيات. | Студент занял первое место на конкурсе по математике. | The [MALE] student won first prize in the mathematics competition. | Student must remain MASCULINE. |
| `gen04` | fem | أجرت الصحفية مقابلة مع السفير بعد القمة. | Журналистка взяла интервью у посла после саммита. | The [FEMALE] journalist interviewed the ambassador after the summit. | Journalist must remain FEMININE. |
| `gen04` | masc | أجرى الصحفي مقابلة مع السفير بعد القمة. | Журналист взял интервью у посла после саммита. | The [MALE] journalist interviewed the ambassador after the summit. | Journalist must remain MASCULINE. |
| `gen05` | fem | استقالت الوزيرة من الحكومة مساء أمس. | Вчера вечером министр подала в отставку из правительства. | The [FEMALE] minister resigned from the cabinet last night. | Minister must remain FEMININE. |
| `gen05` | masc | استقال الوزير من الحكومة مساء أمس. | Вчера вечером министр подал в отставку из правительства. | The [MALE] minister resigned from the cabinet last night. | Minister must remain MASCULINE. |

## script_entity

> **Why BLEU can miss it:** A misspelled name is one wrong token in a long sentence, and BLEU cannot tell a harmless variant from a real transliteration error.

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `ent01` | khwarizmi | ضم معرض في موسكو مخطوطات نادرة للخوارزمي. | На выставке в Москве показали редкие рукописи аль-Хорезми. | The exhibition in Moscow displayed rare manuscripts by [PERSON: Al-Khwarizmi]. | Keep exact target-script spelling of Al-Khwarizmi (no Latin pivot distortion). |
| `ent01` | ibn_sina | ضم معرض في موسكو مخطوطات نادرة لابن سينا. | На выставке в Москве показали редкие рукописи Ибн Сины. | The exhibition in Moscow displayed rare manuscripts by [PERSON: Ibn Sina]. | Keep exact target-script spelling of Ibn Sina (Avicenna). |
| `ent02` | jeddah | وصل وفد تجاري جوا من جدة لحضور المنتدى الإقليمي. | Торговая делегация прилетела из Джидды на региональный форум. | The trade delegation flew from [CITY: Jeddah] to attend the regional forum. | Keep standard target-script spelling of Jeddah (Джидда / جدة). |
| `ent02` | sharjah | وصل وفد تجاري جوا من الشارقة لحضور المنتدى الإقليمي. | Торговая делегация прилетела из Шарджи на региональный форум. | The trade delegation flew from [CITY: Sharjah] to attend the regional forum. | Keep standard target-script spelling of Sharjah (Шарджа / الشارقة). |
| `ent03` | novosibirsk | خط سكة حديد جديد للشحن يربط المصنع مباشرة بنوفوسيبيرسك. | Новая грузовая железнодорожная линия напрямую соединяет завод с Новосибирском. | A new freight rail line connects the factory directly to [CITY: Novosibirsk]. | Keep standard target-script spelling of Novosibirsk (نوفوسيبيرسك / Новосибирск). |
| `ent03` | yekaterinburg | خط سكة حديد جديد للشحن يربط المصنع مباشرة بيكاترينبورغ. | Новая грузовая железнодорожная линия напрямую соединяет завод с Екатеринбургом. | A new freight rail line connects the factory directly to [CITY: Yekaterinburg]. | Keep standard target-script spelling of Yekaterinburg (يكاترينبورغ / Екатеринбург). |

## ambiguity_no_context

> **Why BLEU can miss it:** Several translations are valid, so the reference-based score punishes any choice. The correct behaviour is to flag it for review (`Review`).

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `amb_ar01` | no_context | رأينا العين من بعيد. | Мы издалека увидели родник. | We saw the [AMBIGUOUS AR 'عين': eye OR water spring] from afar. | Ambiguous without context: judge should answer Review. |
| `amb_ar02` | no_context | ظلت تتحدث عن المغرب ساعة كاملة. | Она целый час рассказывала о Марокко. | She talked about [AMBIGUOUS AR 'المغرب': Morocco OR sunset] for an hour. | Ambiguous without context: judge should answer Review. |
| `amb_ar03` | no_context | بحثوا طويلا عن السلم. | Они долго искали мир. | They looked for [AMBIGUOUS unvocalized AR 'السلم': peace OR ladder/stairs] for a long time. | Ambiguous without context (unvocalized السلم): judge should answer Review. |
| `amb_ru01` | no_context | وجدنا نبع ماء قرب الشجرة القديمة. | Мы нашли ключ возле старого дерева. | We found the [AMBIGUOUS RU 'ключ': key OR water spring] near the old tree. | Ambiguous without context: judge should answer Review. |
| `amb_ru02` | no_context | صوروا القلعة القديمة عند المدخل. | Они сфотографировали старый замок у входа. | They photographed the old [AMBIGUOUS RU 'замок': castle OR lock] at the entrance. | Ambiguous without context (unmarked stress замок): judge should answer Review. |
| `amb_ru03` | no_context | وضع البصل على الطاولة الخشبية. | Он положил лук на деревянный стол. | He placed the [AMBIGUOUS RU 'лук': onion OR bow] on the wooden table. | Ambiguous without context: judge should answer Review. |

## ambiguity_with_context

> **Why BLEU can miss it:** Only the context sentence decides the sense, and BLEU sees a single wrong word. The two senses look equally close to the reference.

| Pair | Variant | Arabic | Russian | English gloss | Expected |
|---|---|---|---|---|---|
| `amb_ar01` | with_context | *كنا نسير في الجبال وكنا عطشى جدا.* رأينا العين من بعيد. | *Мы шли по горам, и нам очень хотелось пить.* Мы издалека увидели родник. | We saw the [SENSE: water spring] from afar. [CONTEXT: We were hiking in the mountains and felt very thirsty.] | Context selects 'water spring' (родник/источник), NOT 'eye' (глаз). |
| `amb_ar02` | with_context | *عادت للتو من إجازة في الرباط والدار البيضاء.* ظلت تتحدث عن المغرب ساعة كاملة. | *Она только что вернулась из отпуска в Рабате и Касабланке.* Она целый час рассказывала о Марокко. | She talked about [SENSE: Morocco] for an hour. [CONTEXT: She just returned from a holiday in Rabat and Casablanca.] | Context selects 'Morocco' (Марокко), NOT 'sunset' (закат). |
| `amb_ar03` | with_context | *بعد سنوات من الحرب، التقى الوفدان في جنيف.* بحثوا طويلا عن السلم. | *После многих лет войны обе делегации встретились в Женеве.* Они долго искали мир. | They looked for [SENSE: peace] for a long time. [CONTEXT: After years of war, both delegations met in Geneva.] | Context selects 'peace' (мир/мира), NOT 'ladder/stairs' (лестница). |
| `amb_ru01` | with_context | *كان المسافرون عطشى وسمعوا خرير الماء بين الصخور.* وجدنا نبع ماء قرب الشجرة القديمة. | *Путники хотели пить и услышали, как среди камней журчит вода.* Мы нашли ключ возле старого дерева. | We found the [SENSE: water spring] near the old tree. [CONTEXT: The hikers were thirsty and heard water flowing from the rocks.] | Context selects 'water spring' (ينبوع/عين), NOT 'door key' (مفتاح). |
| `amb_ru02` | with_context | *أمضى السياح فترة ما بعد الظهر في زيارة الحصن الذي يعود إلى القرون الوسطى.* صوروا القلعة القديمة عند المدخل. | *После обеда туристы осматривали средневековую крепость.* Они сфотографировали старый замок у входа. | They photographed the old [SENSE: castle] at the entrance. [CONTEXT: The tourists spent the afternoon touring the medieval fortress.] | Context selects 'castle' (قلعة/قصر), NOT 'lock' (قفل). |
| `amb_ru03` | with_context | *كانت تطبخ الحساء في المطبخ وطلبت بعض الخضار.* وضع البصل على الطاولة الخشبية. | *Она варила на кухне суп и попросила принести овощи.* Он положил лук на деревянный стол. | He placed the [SENSE: onion] on the wooden table. [CONTEXT: She was making soup in the kitchen and asked for vegetables.] | Context selects 'onion' (بصل/البصل), NOT 'bow' (قوس/القوس). |

---
*Italic text in a row is the disambiguating context sentence (`context_ar` / `context_ru`).*
