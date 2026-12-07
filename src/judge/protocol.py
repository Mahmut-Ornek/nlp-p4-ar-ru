"""The 3-round judge protocol (owner: Tuğra). Pure logic, no I/O: easy to unit-test.

Round 1  blind      source + A + B (system names and reference hidden)          -> verdict, evidence
Round 2  swapped    fresh call, B shown first; verdict mapped back to original labels
                    -> position_consistent = (mapped verdict == round-1 verdict)
Round 3  reference  fresh call, original order, reference revealed               -> verdict
                    -> conflict_with_blind = (round-3 verdict != round-1 verdict)
flag_for_bilingual_review = position inconsistent OR blind/reference conflict OR any Review.

Derived verdict used in the analysis (not stored, computed by `final_verdict`):
    round-1 verdict if position-consistent, else "Review".
"""
import random
from dataclasses import dataclass
from typing import Optional

from src.judge.provider import JudgeProvider, JudgeRequest, JudgeResponse

SWAP = {"A": "B", "B": "A", "Tie": "Tie", "Review": "Review"}


def ab_assignment(seed: int, item_set: str, item_id: str, direction: str,
                  sys_x: str, sys_y: str) -> tuple[str, str]:
    """Which system is shown as A in round 1. Deterministic per item, so every judge (and the
    human annotation sheet) sees the same A/B order. Logged via the seed in run_log_judge.jsonl."""
    first, second = sorted((sys_x, sys_y))
    flip = random.Random(f"{seed}|{item_set}|{item_id}|{direction}").random() < 0.5
    return (second, first) if flip else (first, second)


def map_swapped(verdict_in_swapped_frame: str) -> str:
    return SWAP[verdict_in_swapped_frame]


def final_verdict(rec: dict) -> str:
    return rec["round1_blind"]["verdict"] if rec["round2_swapped"]["position_consistent"] else "Review"


def to_system_label(verdict: str, system_a: str, system_b: str) -> str:
    """A/B -> system name, so verdicts are comparable across judges/humans regardless of order."""
    return {"A": system_a, "B": system_b}.get(verdict, verdict)


@dataclass
class ItemInput:
    id: str
    item_set: str
    direction: str
    src_lang: str
    tgt_lang: str
    source: str
    reference: str
    context: Optional[str]
    system_A: str
    system_B: str
    output_A: str
    output_B: str


def run_three_rounds(judge: JudgeProvider, it: ItemInput, prompt_version: str,
                     judge_model: str) -> tuple[dict, dict]:
    """-> (JudgeRecord dict per CONTRACTS.md, raw audit dict). Three independent stateless calls."""
    base = dict(source=it.source, src_lang=it.src_lang, tgt_lang=it.tgt_lang, context=it.context)
    r1: JudgeResponse = judge.judge(JudgeRequest(candidate_a=it.output_A, candidate_b=it.output_B, **base))
    r2: JudgeResponse = judge.judge(JudgeRequest(candidate_a=it.output_B, candidate_b=it.output_A, **base))
    r3: JudgeResponse = judge.judge(JudgeRequest(candidate_a=it.output_A, candidate_b=it.output_B,
                                                 reference=it.reference, **base))
    r2_mapped = map_swapped(r2.verdict)
    consistent = r2_mapped == r1.verdict
    conflict = r3.verdict != r1.verdict
    flag = (not consistent) or conflict or "Review" in (r1.verdict, r2_mapped, r3.verdict)
    record = {
        "id": it.id, "item_set": it.item_set, "direction": it.direction,
        "judge_model": judge_model, "prompt_version": prompt_version,
        "system_A": it.system_A, "system_B": it.system_B,
        "round1_blind": {"verdict": r1.verdict, "evidence": r1.evidence},
        "round2_swapped": {"verdict_mapped_to_orig": r2_mapped, "position_consistent": consistent},
        "round3_with_ref": {"verdict": r3.verdict, "conflict_with_blind": conflict,
                            "flag_for_bilingual_review": flag},
        "cost_usd": round(r1.cost_usd + r2.cost_usd + r3.cost_usd, 8),
    }
    audit = {"id": it.id, "item_set": it.item_set, "direction": it.direction, "judge_model": judge_model,
             "prompt_version": prompt_version, "system_A": it.system_A, "system_B": it.system_B,
             "round2_raw_verdict_swapped_frame": r2.verdict,
             "evidence": {"r1": r1.evidence, "r2": r2.evidence, "r3": r3.evidence},
             "raw": {"r1": r1.raw, "r2": r2.raw, "r3": r3.raw},
             "cost": {"r1": r1.cost_usd, "r2": r2.cost_usd, "r3": r3.cost_usd}}
    return record, audit
