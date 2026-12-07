"""THE file contracts (see CONTRACTS.md). If you need a new field, open a PR here first.

Every record is validated with `python -m scripts.validate <kind> <file>` before merge.
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

ItemSet = Literal["flores_dev", "flores_devtest", "diagnostic", "domain_train", "domain_dev", "domain_test"]
Direction = Literal["ar->ru", "ru->ar"]
Verdict = Literal["A", "B", "Tie", "Review"]
Category = Literal[
    "general", "domain",
    "polarity_flip", "role_swap", "gender_pivot_trap", "script_entity",
    "ambiguity_no_context", "ambiguity_with_context",
]
ErrorType = Literal[
    "polarity", "role_swap", "gender_erasure", "entity_drift", "omission",
    "addition", "mistranslation", "wrong_script_or_copy", "fluency", "other",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- A. input items: data/*.jsonl ----------
class InputItem(_Strict):
    id: str                       # e.g. flores_devtest_0001, diag_017a, unpc_000123
    item_set: ItemSet
    doc_id: str                   # split/grouping unit; never split a doc_id across sets
    ar: str
    ru: str
    en_ref: Optional[str] = None  # FLORES only (English original); null elsewhere
    category: Category
    topic: Optional[str] = None   # FLORES metadata
    # --- diagnostic-only fields ---
    pair_id: Optional[str] = None       # both halves of a minimal pair share it
    variant: Optional[str] = None       # e.g. "positive"/"negative", "fem"/"masc"
    context_ar: Optional[str] = None    # preceding sentence (ambiguity_with_context)
    context_ru: Optional[str] = None
    expected: Optional[str] = None      # English description of the required behaviour
    # Optional machine-checkable markers for the TARGET side (added in step 2, all optional).
    # A list = alternatives: required -> at least one must appear; forbidden -> none may appear.
    # Whole-token match after normalisation; "re:<regex>" for a regex. See docs/diagnostic_authoring.md
    required_ar: Optional[list[str]] = None
    forbidden_ar: Optional[list[str]] = None
    required_ru: Optional[list[str]] = None
    forbidden_ru: Optional[list[str]] = None

    @model_validator(mode="after")
    def _diag_fields(self):
        if self.item_set == "diagnostic":
            if self.category in ("general", "domain"):
                raise ValueError("diagnostic items need a diagnostic category")
            if not (self.pair_id and self.variant and self.expected):
                raise ValueError("diagnostic items need pair_id, variant, expected")
            if self.category == "ambiguity_with_context" and not (self.context_ar and self.context_ru):
                raise ValueError("ambiguity_with_context needs context_ar and context_ru")
        return self


# ---------- B. predictions: outputs/predictions/*.jsonl ----------
class Prediction(_Strict):
    id: str
    item_set: ItemSet
    direction: Direction
    system: str = Field(pattern=r"^[a-z0-9_]+$")   # nllb_direct, nllb_pivot, nllb_direct_greedy ...
    model: str                                     # facebook/nllb-200-distilled-600M (+ adapter path)
    decoding: str                                  # "beam4" | "greedy"
    prediction: str
    pivot_en: Optional[str] = None                 # REQUIRED for pivot systems, null otherwise
    latency_ms: float = Field(ge=0)                # pivot: both hops summed
    # Optional copies for human readability. Scripts always join source/reference from
    # data/*.jsonl by id; if present here they must match (checked by the validator).
    source: Optional[str] = None
    reference: Optional[str] = None

    @model_validator(mode="after")
    def _pivot(self):
        is_pivot = "pivot" in self.system
        if is_pivot and not self.pivot_en:
            raise ValueError("pivot systems must store pivot_en")
        if not is_pivot and self.pivot_en is not None:
            raise ValueError("non-pivot systems must have pivot_en = null")
        return self


# ---------- C. judge records: outputs/evals/judge_*.jsonl ----------
class Round1(_Strict):
    verdict: Verdict
    evidence: str


class Round2(_Strict):
    verdict_mapped_to_orig: Verdict     # already mapped back to the ORIGINAL A/B labels
    position_consistent: bool


class Round3(_Strict):
    verdict: Verdict
    conflict_with_blind: bool
    flag_for_bilingual_review: bool


class JudgeRecord(_Strict):
    id: str
    item_set: ItemSet
    direction: Direction
    judge_model: str
    prompt_version: str
    system_A: str
    system_B: str
    round1_blind: Round1
    round2_swapped: Round2
    round3_with_ref: Round3
    cost_usd: Optional[float] = None


# ---------- D. human annotations: outputs/evals/human_eval_*.jsonl ----------
class HumanRecord(_Strict):
    id: str
    item_set: ItemSet
    direction: Direction
    annotator: str
    system_A: str
    system_B: str
    verdict: Verdict
    error_span: Optional[str] = None       # span in the LOSING candidate (null if Tie/no error)
    error_type: Optional[ErrorType] = None
    severity: Optional[Literal["minor", "major"]] = None
    note: Optional[str] = None


SCHEMAS = {
    "input": InputItem,
    "prediction": Prediction,
    "judge": JudgeRecord,
    "human": HumanRecord,
}
