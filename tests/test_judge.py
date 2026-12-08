"""Unit tests for Tuğra's 3-round judge engine, providers, and reliability/kappa metrics."""
import json

import pytest

from src.common.schemas import JudgeRecord
from src.judge import prompts, run_judge
from src.judge.protocol import ItemInput, ab_assignment, final_verdict, run_three_rounds, to_system_label
from src.judge.provider import JudgeProvider, JudgeRequest, JudgeResponse
from src.judge.providers.base import ChatLLMJudge, ProviderError
from src.judge.providers.jev import JevProvider, summarise_jev
from src.judge.providers.llm import AnthropicJudge, CohereJudge, GeminiJudge, OpenAICompatJudge
from src.judge.reliability import abstention, cohen_kappa, fleiss_kappa, human_agreement, judge_agreement


# ---------------- prompt & parsing ----------------
def test_parse_llm_json_variants():
    v, ev, _ = prompts.parse_llm_json('{"verdict": "A", "evidence": "keeps feminine doctor"}')
    assert v == "A" and "feminine" in ev

    fenced = 'Sure!\n```json\n{"verdict": "Candidate B", "evidence": "no negation drop"}\n```'
    v, ev, _ = prompts.parse_llm_json(fenced)
    assert v == "B" and "negation" in ev

    v, _, _ = prompts.parse_llm_json("I think verdict: Tie because both match.")
    assert v == "Tie"

    v, _, _ = prompts.parse_llm_json("completely unrelated text")
    assert v is None


def test_chat_messages_round1_vs_round3_and_context():
    sys1, usr1 = prompts.chat_messages("src", "candA", "candB", "ar", "ru")
    assert "Arabic" in sys1 and "Russian" in sys1
    assert "REFERENCE TRANSLATION" not in usr1 and "PRECEDING CONTEXT" not in usr1

    _, usr3 = prompts.chat_messages("src", "candA", "candB", "ar", "ru", reference="refRU", context="ctxAR")
    assert "REFERENCE TRANSLATION" in usr3 and "refRU" in usr3
    assert "PRECEDING CONTEXT" in usr3 and "ctxAR" in usr3


# ---------------- Jev provider ----------------
def _jev_answers(choice="A", p_a=0.85, p_b=0.10, p_tie=0.03, p_rev=0.02, ambig=0.10):
    ans = {
        "verdict": {"type": "choice", "choice": choice, "confidence": 0.80,
                    "probabilities": {"A": p_a, "B": p_b, "Tie": p_tie, "Review": p_rev}},
        "ambiguous": {"type": "noul", "noul": ambig},
    }
    for c in ("A", "B"):
        for k in prompts.JEV_CHECKS:
            ans[f"{c}_{k}"] = {"type": "noul", "noul": 0.9 if c == "A" else 0.4}
    return ans


def test_summarise_jev_confident_lowconf_and_ambiguous():
    v, ev = summarise_jev(_jev_answers("A", 0.85, 0.10, 0.03, 0.02, ambig=0.10), threshold=0.5, ambig_threshold=0.85)
    assert v == "A" and "jev choice=A" in ev and "A[meaning=0.90" in ev

    v_low, ev_low = summarise_jev(_jev_answers("A", 0.42, 0.38, 0.15, 0.05, ambig=0.10), threshold=0.5)
    assert v_low == "Review" and "p_max=0.42<0.5" in ev_low

    v_amb, ev_amb = summarise_jev(_jev_answers("A", 0.85, 0.10, 0.03, 0.02, ambig=0.92), threshold=0.5, ambig_threshold=0.85)
    assert v_amb == "Review" and "ambig=0.92>=0.85" in ev_amb


def test_jev_provider_http_mocked(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    p = JevProvider()
    seen = {}

    def fake_post(url, payload, headers):
        seen.update(url=url, payload=payload, headers=headers)
        return {"model": "jev-1.14.0", "answers": _jev_answers("B", 0.1, 0.82, 0.05, 0.03, 0.05),
                "usage": {"input_tokens": 1000, "output_tokens": 0}}

    monkeypatch.setattr(p, "post_json", fake_post)
    resp = p.judge(JudgeRequest("س", "а", "б", "ar", "ru", reference="реф", context="конт"))
    assert seen["url"].endswith("/v1/systemone")
    assert seen["payload"]["state"]["reference_translation"] == "реф"
    assert seen["payload"]["state"]["context"] == "конт"
    assert "ambiguous" in seen["payload"]["questions"]
    assert p.resolved_model == "jev-1.14.0"
    assert resp.verdict == "B"
    assert abs(resp.cost_usd - 0.000042) < 1e-9


# ---------------- Chat LLM providers ----------------
def test_chat_llm_parse_retry_fallback():
    class GarbageJudge(ChatLLMJudge):
        name = "garbage"
        price_in = 1.0
        price_out = 2.0

        def __init__(self):
            super().__init__()
            self.calls = 0

        def _complete(self, system, user):
            self.calls += 1
            return "not json at all", 100, 50

    j = GarbageJudge()
    r = j.judge(JudgeRequest("src", "a", "b", "ar", "ru"))
    assert j.calls == 2
    assert r.verdict == "Review" and r.evidence.startswith("parse_error")
    assert abs(r.cost_usd - 2 * (100 * 1.0 + 50 * 2.0) / 1e6) < 1e-12


def test_council_providers_http_mocked(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")

    # Gemini
    g = GeminiJudge()
    monkeypatch.setattr(g, "post_json", lambda u, p, h: {
        "candidates": [{"content": {"parts": [{"text": '{"verdict":"A","evidence":"better"}'}]}}],
        "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 40, "thoughtsTokenCount": 0},
    })
    rg = g.judge(JudgeRequest("s", "a", "b", "ar", "ru"))
    assert rg.verdict == "A" and rg.cost_usd > 0

    # OpenAI (with 400 fallback for models rejecting temperature/response_format)
    o = OpenAICompatJudge("openai")
    calls = []

    def fake_oai(u, p, h):
        calls.append(dict(p))
        if len(calls) == 1:
            raise ProviderError("bad temp", status=400, body="unsupported parameter: temperature")
        return {"choices": [{"message": {"content": '{"verdict":"Tie","evidence":"equal"}'}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 30}}

    monkeypatch.setattr(o, "post_json", fake_oai)
    ro = o.judge(JudgeRequest("s", "a", "b", "ar", "ru"))
    assert ro.verdict == "Tie" and len(calls) == 2 and "temperature" not in calls[1]

    # Anthropic
    a = AnthropicJudge()
    monkeypatch.setattr(a, "post_json", lambda u, p, h: {
        "content": [{"type": "text", "text": '{"verdict":"B","evidence":"accurate"}'}],
        "usage": {"input_tokens": 300, "output_tokens": 50},
    })
    ra = a.judge(JudgeRequest("s", "a", "b", "ar", "ru"))
    assert ra.verdict == "B" and ra.cost_usd > 0

    # Cohere
    monkeypatch.setenv("COHERE_API_KEY", "k")
    c = CohereJudge()
    monkeypatch.setattr(c, "post_json", lambda u, p, h: {
        "message": {"role": "assistant", "content": [{"type": "text", "text": '{"verdict":"A","evidence":"clear"}'}]},
        "meta": {"tokens": {"input_tokens": 320, "output_tokens": 45}},
    })
    rc = c.judge(JudgeRequest("s", "a", "b", "ar", "ru"))
    assert rc.verdict == "A" and rc.cost_usd == 0.0

    # Qwen local (lazy torch/transformers, tested via _complete stub)
    from src.judge.providers import make_provider, output_name
    q = make_provider("qwen")
    monkeypatch.setattr(q, "_complete", lambda s, u: ('{"verdict":"B","evidence":"keeps gender"}', 250, 40))
    rq = q.judge(JudgeRequest("s", "a", "b", "ar", "ru"))
    assert rq.verdict == "B" and rq.cost_usd == 0.0 and output_name("qwen") == "judge_council_qwen.jsonl"


# ---------------- 3-round protocol ----------------
def _item():
    return ItemInput(id="flores_devtest_0001", item_set="flores_devtest", direction="ar->ru",
                     src_lang="ar", tgt_lang="ru", source="SRC", reference="REF", context=None,
                     system_A="nllb_direct", system_B="nllb_pivot", output_A="GOOD", output_B="BAD")


class _RecordingJudge(JudgeProvider):
    name = "rec"

    def __init__(self, fn):
        self.fn = fn
        self.reqs = []

    def judge(self, req: JudgeRequest) -> JudgeResponse:
        self.reqs.append(req)
        return JudgeResponse(self.fn(req), "ev", raw="raw", cost_usd=0.001)


def test_three_round_consistent_and_swapped_properly():
    j = _RecordingJudge(lambda r: "A" if r.candidate_a == "GOOD" else "B")
    rec, audit = run_three_rounds(j, _item(), "v1", "rec:1")
    JudgeRecord.model_validate(rec)
    assert len(j.reqs) == 3
    assert j.reqs[0].reference is None and j.reqs[1].reference is None and j.reqs[2].reference == "REF"
    assert (j.reqs[0].candidate_a, j.reqs[0].candidate_b) == ("GOOD", "BAD")
    assert (j.reqs[1].candidate_a, j.reqs[1].candidate_b) == ("BAD", "GOOD")
    assert rec["round1_blind"]["verdict"] == "A"
    assert rec["round2_swapped"] == {"verdict_mapped_to_orig": "A", "position_consistent": True}
    assert rec["round3_with_ref"] == {"verdict": "A", "conflict_with_blind": False,
                                      "flag_for_bilingual_review": False}
    assert final_verdict(rec) == "A"
    assert abs(rec["cost_usd"] - 0.003) < 1e-9
    assert audit["round2_raw_verdict_swapped_frame"] == "B"


def test_three_round_position_bias_and_ref_conflict():
    # Always picks slot A -> inconsistent on swap
    biased = _RecordingJudge(lambda r: "A")
    rec, _ = run_three_rounds(biased, _item(), "v1", "biased:1")
    JudgeRecord.model_validate(rec)
    assert rec["round2_swapped"] == {"verdict_mapped_to_orig": "B", "position_consistent": False}
    assert rec["round3_with_ref"]["flag_for_bilingual_review"] is True
    assert final_verdict(rec) == "Review"

    # Consistent blind (picks GOOD), flips when ref revealed
    flipper = _RecordingJudge(lambda r: ("B" if r.reference else ("A" if r.candidate_a == "GOOD" else "B")))
    rec2, _ = run_three_rounds(flipper, _item(), "v1", "flip:1")
    JudgeRecord.model_validate(rec2)
    assert rec2["round2_swapped"]["position_consistent"] is True
    assert rec2["round3_with_ref"]["conflict_with_blind"] is True
    assert rec2["round3_with_ref"]["flag_for_bilingual_review"] is True


def test_ab_assignment_deterministic_and_balanced():
    a1 = ab_assignment(42, "flores_devtest", "flores_devtest_0001", "ar->ru", "nllb_direct", "nllb_pivot")
    a2 = ab_assignment(42, "flores_devtest", "flores_devtest_0001", "ar->ru", "nllb_pivot", "nllb_direct")
    assert a1 == a2
    firsts = [ab_assignment(42, "flores_devtest", f"id_{i}", "ar->ru", "nllb_direct", "nllb_pivot")[0]
              for i in range(200)]
    assert 70 <= firsts.count("nllb_direct") <= 130


# ---------------- reliability & kappa ----------------
def test_cohen_and_fleiss_kappa():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"])["kappa"] == 1.0
    # 20 items: 10 (a,a), 5 (b,b), 2 (a,b), 3 (b,a) -> po=0.75, pa=0.6*0.65+0.4*0.35=0.53 -> k=(.75-.53)/.47
    x = ["a"] * 12 + ["b"] * 8
    y = ["a"] * 10 + ["b"] * 2 + ["a"] * 3 + ["b"] * 5
    res = cohen_kappa(x, y)
    assert abs(res["kappa"] - (0.75 - 0.53) / 0.47) < 1e-3
    assert fleiss_kappa([["a", "a", "a"], ["b", "b", "b"], ["a", "a", "a"]])["kappa"] == 1.0


def _jrec(iid, item_set, direction, sa, sb, r1, consistent=True, r3=None):
    r3 = r3 or r1
    return {
        "id": iid, "item_set": item_set, "direction": direction, "judge_model": "j",
        "prompt_version": "v1", "system_A": sa, "system_B": sb,
        "round1_blind": {"verdict": r1, "evidence": "ok"},
        "round2_swapped": {"verdict_mapped_to_orig": r1 if consistent else "B",
                           "position_consistent": consistent},
        "round3_with_ref": {"verdict": r3, "conflict_with_blind": r3 != r1,
                            "flag_for_bilingual_review": (not consistent) or (r3 != r1)},
        "cost_usd": 0.0,
    }


def test_reliability_order_invariance_human_kappa_and_abstention():
    # j1 and j2 see OPPOSITE A/B orders but agree on the winning system every time -> kappa = 1.0
    j1, j2, h_ar, h_ru = {}, {}, {}, {}
    for i, d in enumerate(["ar->ru", "ar->ru", "ru->ar", "ru->ar"]):
        iid = f"flores_devtest_{i:04d}"
        k = ("flores_devtest", d, iid, ("nllb_direct", "nllb_pivot"))
        win_v = "A" if i % 2 == 0 else "B"
        opp_v = "B" if win_v == "A" else "A"
        j1[k] = _jrec(iid, "flores_devtest", d, "nllb_direct", "nllb_pivot", win_v)
        j2[k] = _jrec(iid, "flores_devtest", d, "nllb_pivot", "nllb_direct", opp_v)
        h_ar[k] = {"id": iid, "item_set": "flores_devtest", "direction": d, "annotator": "shahem",
                   "system_A": "nllb_direct", "system_B": "nllb_pivot", "verdict": win_v}
        h_ru[k] = {"id": iid, "item_set": "flores_devtest", "direction": d, "annotator": "ibrahim",
                   "system_A": "nllb_pivot", "system_B": "nllb_direct", "verdict": opp_v}

    ja = judge_agreement({"jev": j1, "gemini": j2}, {})
    assert ja["pairwise_cohen"]["gemini~jev"]["ALL"]["final"]["kappa"] == 1.0
    assert ja["disagreements"]["gemini~jev"]["n"] == 0

    ha = human_agreement({"shahem": h_ar, "ibrahim": h_ru}, {"jev": j1})
    assert ha["human_human"]["ibrahim~shahem"]["ALL"]["kappa"] == 1.0
    assert ha["human_human"]["ibrahim~shahem"]["flores_devtest|ar->ru"]["kappa"] == 1.0
    assert ha["human_judge"]["human_consensus~jev"]["flores_devtest|ru->ar"]["final"]["kappa"] == 1.0

    # Abstention on diagnostic ambiguity pairs
    cats = {"d1a": "ambiguity_no_context", "d1b": "ambiguity_with_context",
            "d2a": "ambiguity_no_context", "d2b": "ambiguity_with_context"}
    jd = {
        ("diagnostic", "ar->ru", "d1a", ("nllb_direct", "nllb_pivot")):
            _jrec("d1a", "diagnostic", "ar->ru", "nllb_direct", "nllb_pivot", "Review"),  # right
        ("diagnostic", "ar->ru", "d1b", ("nllb_direct", "nllb_pivot")):
            _jrec("d1b", "diagnostic", "ar->ru", "nllb_direct", "nllb_pivot", "A"),       # right
        ("diagnostic", "ar->ru", "d2a", ("nllb_direct", "nllb_pivot")):
            _jrec("d2a", "diagnostic", "ar->ru", "nllb_direct", "nllb_pivot", "B"),       # wrong (should abstain)
        ("diagnostic", "ar->ru", "d2b", ("nllb_direct", "nllb_pivot")):
            _jrec("d2b", "diagnostic", "ar->ru", "nllb_direct", "nllb_pivot", "Tie"),     # right
    }
    ab = abstention({"jev": jd}, cats)["jev"]["final"]
    assert ab["no_context_abstained"] == 0.5
    assert ab["with_context_decided"] == 1.0
    assert ab["abstention_accuracy"] == 0.75


def test_prompt_freeze_gate(monkeypatch):
    monkeypatch.setattr(prompts, "PROMPT_FROZEN", False)
    with pytest.raises(SystemExit, match="not frozen"):
        run_judge.main(["--judge", "jev", "--item-set", "flores_devtest", "--n", "1"])


def test_to_system_label():
    assert to_system_label("A", "nllb_direct", "nllb_pivot") == "nllb_direct"
    assert to_system_label("B", "nllb_direct", "nllb_pivot") == "nllb_pivot"
    assert to_system_label("Tie", "nllb_direct", "nllb_pivot") == "Tie"
    assert to_system_label("Review", "nllb_direct", "nllb_pivot") == "Review"
