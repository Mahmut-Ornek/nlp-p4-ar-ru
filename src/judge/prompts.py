"""Judge prompts (owner: Tuğra). ONE place for every prompt the judges see.

Rules (see docs/judge.md):
* Prompts are tuned on `flores_dev` ONLY. Every edit bumps PROMPT_VERSION.
* When the prompt is final, set PROMPT_FROZEN = True and commit. `run_judge` refuses to touch
  flores_devtest / diagnostic / domain_test with an unfrozen prompt (unless --allow-unfrozen,
  which is meant for mock dry-runs only).
* The same wording is used by the chat LLMs (as text) and by Jev (as Choice/Noul criteria),
  so all council members judge the same task.
"""
import json
import re
from typing import Optional

PROMPT_VERSION = "v1"
PROMPT_FROZEN = False

LANG_NAMES = {"ar": "Arabic (Modern Standard Arabic)", "ru": "Russian", "en": "English"}
VERDICTS = ("A", "B", "Tie", "Review")

# --------------------------------------------------------------------------- chat LLM prompts
SYSTEM_PROMPT = """You are a strict bilingual evaluator of {src_name} -> {tgt_name} machine translation.
You compare two candidate translations of the same source sentence and decide which one is the more
ACCURATE and COMPLETE rendering of the source meaning. Fluency matters only when meaning is equal.

Check, in this order:
1. Participants: who does what to whom (roles must not be swapped).
2. Actions and polarity: verbs, tense, negation (a dropped or added "not" is a critical error).
3. Details: numbers, dates, named entities (correct spelling in the target script), and the
   grammatical gender of people (e.g. a female doctor/student must stay female). English-style
   gender-neutral or masculine-default renderings of a clearly feminine source are errors.
4. Omissions / additions / hallucinations.
5. Only then: fluency and naturalness in {tgt_name}.

Verdict options:
- "A": candidate A is clearly better.
- "B": candidate B is clearly better.
- "Tie": both are equally good, or equally bad, or differ only in acceptable paraphrase.
- "Review": you cannot decide reliably, e.g. the source is genuinely ambiguous and the given context
  (if any) does not resolve which reading is correct, or you are not confident in the language.

The order in which the candidates are shown is random and carries no information.
Answer with ONE JSON object and nothing else."""

ROUND1_USER = """{context_block}SOURCE ({src_name}):
{source}

CANDIDATE A ({tgt_name}):
{candidate_a}

CANDIDATE B ({tgt_name}):
{candidate_b}

Return exactly this JSON:
{{"participants": ["..."], "actions": ["..."], "details": ["..."],
  "verdict": "A" | "B" | "Tie" | "Review",
  "evidence": "max 30 English words naming the decisive difference; quote at most 3 words of any text"}}
participants/actions/details = what the SOURCE contains (short English notes)."""

ROUND3_EXTRA = """
REFERENCE TRANSLATION ({tgt_name}, human-made; it may itself have been translated via English, so
the SOURCE stays authoritative. Do not penalise a candidate that is faithful to the source where the
reference differs, e.g. in grammatical gender):
{reference}
"""

CONTEXT_BLOCK = """PRECEDING CONTEXT ({src_name}, use it to resolve ambiguity):
{context}

"""


def chat_messages(source: str, candidate_a: str, candidate_b: str, src_lang: str, tgt_lang: str,
                  reference: Optional[str] = None, context: Optional[str] = None) -> tuple[str, str]:
    """Return (system, user) strings for one stateless judge call."""
    names = {"src_name": LANG_NAMES[src_lang], "tgt_name": LANG_NAMES[tgt_lang]}
    system = SYSTEM_PROMPT.format(**names)
    user = ROUND1_USER.format(
        context_block=CONTEXT_BLOCK.format(context=context, **names) if context else "",
        source=source, candidate_a=candidate_a, candidate_b=candidate_b, **names)
    if reference is not None:
        # put the reference before the answer format so the format stays the last thing read
        head, tail = user.split("Return exactly this JSON:", 1)
        user = head + ROUND3_EXTRA.format(reference=reference, **names) + "\nReturn exactly this JSON:" + tail
    return system, user


# --------------------------------------------------------------------------- Jev (System One)
# Jev does not generate text: it answers typed questions over a structured `state`.
# Verdict = Choice; evidence = Noul probabilities for each check, rendered into a short string.
JEV_VERDICT_INSTRUCTIONS = (
    "Which candidate translation is the more accurate and complete rendering of `source` "
    "into the target language? Meaning (participants, actions, negation, numbers, names, "
    "grammatical gender of people) matters more than fluency. The candidate order is random.")
JEV_VERDICT_CRITERIA = {
    "A": "candidate_A is clearly more accurate than candidate_B",
    "B": "candidate_B is clearly more accurate than candidate_A",
    "Tie": "both candidates are equally accurate, or equally wrong, or differ only by acceptable paraphrase",
    "Review": "cannot be decided: the source is genuinely ambiguous and `context` does not resolve which reading is right",
}
JEV_CHECKS = {
    "meaning": "`{c}` keeps the participants, actions and negation/polarity of `source`",
    "details": "`{c}` keeps the numbers, dates and named entities of `source`, with names correctly written in the target script",
    "gender": "`{c}` keeps the grammatical gender of every person mentioned in `source` (no masculine or neutral default for a female person)",
    "complete": "`{c}` neither omits nor adds information compared with `source`",
}


def jev_state(source: str, candidate_a: str, candidate_b: str, src_lang: str, tgt_lang: str,
              reference: Optional[str] = None, context: Optional[str] = None) -> dict:
    state = {"task": "compare two machine translations of the same source sentence",
             "source_language": LANG_NAMES[src_lang], "target_language": LANG_NAMES[tgt_lang]}
    if context:
        state["context"] = context
    state["source"] = source
    if reference is not None:
        state["reference_translation"] = reference
        state["note"] = ("reference_translation is a human translation that may have been made via English; "
                         "source is authoritative")
    state["candidate_A"] = candidate_a
    state["candidate_B"] = candidate_b
    return state


def jev_questions() -> dict:
    q = {
        "verdict": {"type": "choice", "instructions": JEV_VERDICT_INSTRUCTIONS,
                    "criteria": dict(JEV_VERDICT_CRITERIA)},
        # Companion Noul (official TypeSafe pattern): detects genuinely unresolved source ambiguity
        "ambiguous": {"type": "noul", "instructions": (
            "Is `source` genuinely ambiguous (for example unclear pronoun, grammatical gender, or "
            "modifier attachment) with no supplied `context` resolving which reading is intended, "
            "so that a human translator would have to guess?")},
    }
    for cand in ("A", "B"):
        for key, text in JEV_CHECKS.items():
            q[f"{cand}_{key}"] = {"type": "noul", "instructions": text.format(c=f"candidate_{cand}")}
    return q


# --------------------------------------------------------------------------- parsing
_JSON_RE = re.compile(r"\{.*\}", re.S)


def normalise_verdict(v) -> Optional[str]:
    if not isinstance(v, str):
        return None
    t = v.strip().strip('"\'.').lower()
    table = {"a": "A", "candidate a": "A", "b": "B", "candidate b": "B", "tie": "Tie", "equal": "Tie",
             "review": "Review", "abstain": "Review", "unsure": "Review"}
    return table.get(t)


def parse_llm_json(text: str) -> tuple[Optional[str], str, dict]:
    """-> (verdict or None if unparseable, evidence, parsed dict). Tolerates ```json fences."""
    if not text:
        return None, "", {}
    m = _JSON_RE.search(text)
    obj = {}
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = {}
    verdict = normalise_verdict(obj.get("verdict")) if isinstance(obj, dict) else None
    if verdict is None:  # last resort: a bare verdict word
        m2 = re.search(r'"?verdict"?\s*[:=]\s*"?(A|B|Tie|Review)\b', text, re.I)
        verdict = normalise_verdict(m2.group(1)) if m2 else None
    evidence = str(obj.get("evidence", "")).strip() if isinstance(obj, dict) else ""
    return verdict, evidence[:400], obj if isinstance(obj, dict) else {}
