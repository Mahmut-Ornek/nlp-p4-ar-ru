# 3-Round LLM-as-a-Judge & Council Engine (Owner: Tuğra)

This module implements the 3-round pairwise MT judge protocol, TypeSafe AI **Jev** + multi-provider
LLM Council, and reliability/calibration metrics defined in [CONTRACTS.md](../CONTRACTS.md).

## Architecture

| File | Role |
|---|---|
| `src/judge/provider.py` | Authoritative `JudgeProvider`, `JudgeRequest`, `JudgeResponse` interface |
| `src/judge/prompts.py` | Single source of truth for chat-LLM prompts, Jev Choice/Noul schema, `PROMPT_VERSION`, and `PROMPT_FROZEN` gate |
| `src/judge/providers/base.py` | Stdlib HTTP client (`urllib`), retry/backoff on `429`/`5xx`/`529`, RPM throttling, JSON parse fallback |
| `src/judge/providers/jev.py` | **Jev** (`POST /v1/systemone`): `verdict` Choice + `ambiguous` Companion Noul + 8 quality Nouls + probability-thresholded `Review` abstention |
| `src/judge/providers/llm.py` | **Council providers**: `gemini`, `cohere`, `nvidia`, `sambanova`, `groq`, `openrouter`, `openai`, `anthropic` (all stateless, `temperature=0`) |
| `src/judge/providers/qwen_local.py` | **Open-weights council judge (`qwen`)**: `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 on Colab T4, `$0`, no API key); notebook at `src/judge/colab_qwen_judge.ipynb` |
| `src/judge/providers/mock.py` | Offline heuristic & random judges for zero-cost dry-runs and CI |
| `src/judge/protocol.py` | Pure 3-round execution (Blind -> Swapped fresh call -> Reference revealed) + seeded per-item A/B assignment |
| `src/judge/items.py` | Joins `data/<item_set>.jsonl` + `outputs/predictions/*.jsonl` under a single seeded permutation |
| `src/judge/run_judge.py` | CLI runner with resume, `--max-cost` cap, `PROMPT_FROZEN` guard, and per-run metadata logging (`run_log_judge.jsonl`) |
| `src/judge/reliability.py` | Computes Position Consistency %, pairwise Cohen's $\kappa$, Fleiss' $\kappa$, Human–Human & Human–Judge $\kappa$ per direction, and ambiguity abstention accuracy -> `kappa_summary.json` + `judge_summary.md` |
| `src/judge/make_dev_candidates.py` | Generates perturbed `flores_dev` candidate pairs for local tuning before NLLB dev predictions exist |
| `src/judge/export_review_queue.py` | Exports blind human annotation sheets and the Round-3 conflict resolution queue locally (gitignored) |

## Protocol Summary

For each item `(item_set, id, direction)`:
1. **Seeded A/B Randomisation:** `ab_assignment(SEED, item_set, id, direction, sys_x, sys_y)` fixes which system is shown as `A` in Round 1 (logged in `run_log_judge.jsonl`).
2. **Round 1 (Blind):** Stateless call with `source`, `candidate_a`, `candidate_b` (no system names, no reference; `context_{src}` included only for `ambiguity_with_context`). Returns `verdict ∈ {A, B, Tie, Review}` + short `evidence`.
3. **Round 2 (Position-Bias Swap):** Independent stateless call with `candidate_a` and `candidate_b` swapped. Verdict is mapped back to Round-1 labels (`A↔B`) to compute `position_consistent`. Inconsistent items resolve to `Review` in `final_verdict`.
4. **Round 3 (Reference Revealed):** Independent stateless call in original order with `reference` shown (noting FLORES+ references may come via English). Records `conflict_with_blind` and `flag_for_bilingual_review`.

## Workflow Commands

### 1. Offline Dry-Run (No API keys / No FLORES access needed)
```bash
python -m scripts.make_mock_data --out /tmp/mock
python -m src.data.export_flores --local-dir /tmp/mock/flores_snapshot
python -m src.judge.run_judge --judge mock --item-set flores_devtest --n 20 --pred-dir /tmp/mock/predictions --allow-unfrozen
python -m src.judge.run_judge --judge mock_random --item-set flores_devtest --n 20 --pred-dir /tmp/mock/predictions --allow-unfrozen
python -m src.judge.reliability
python -m scripts.validate judge outputs/evals/judge_*.jsonl
```
*(Delete the mock outputs afterwards.)*

### 2. Dev-Only Prompt Tuning & 10-Item Jev Budget Dry-Run
Never tune prompts on `flores_devtest`. Always tune strictly on `flores_dev` and bump `PROMPT_VERSION` after edits:
```bash
# If NLLB flores_dev predictions aren't ready yet, create local dev pairs:
python -m src.judge.make_dev_candidates --n 60

# 10-item Jev cost dry-run (5 ar->ru + 5 ru->ar = 10 items = 30 API calls)
python -m src.judge.run_judge --judge jev --item-set flores_dev --n 5 --pred-dir outputs/judge_dev_candidates --systems dev_light dev_heavy

# Sanity check (intact vs truncated copy; judge should pick intact)
python -m src.judge.run_judge --judge jev --item-set flores_dev --n 15 --sanity --pred-dir outputs/judge_dev_candidates --systems dev_light dev_heavy
python -m src.judge.reliability --tuning v1
```
Once satisfied with `flores_dev` consistency and sanity accuracy, set `PROMPT_FROZEN = True` in `src/judge/prompts.py` and commit.

### 3. Full Council Run (After İbrahim merges `outputs/predictions/*.jsonl`)
```bash
# Primary judge: Jev (200 per direction on flores_devtest + full diagnostic suite)
python -m src.judge.run_judge --judge jev --item-set flores_devtest --n 200 --max-cost 4.50
python -m src.judge.run_judge --judge jev --item-set diagnostic --max-cost 4.50

# Council judges (pick 2 distinct LLM providers, e.g. gemini + groq or openai + anthropic)
python -m src.judge.run_judge --judge gemini --item-set flores_devtest --n 200
python -m src.judge.run_judge --judge gemini --item-set diagnostic
python -m src.judge.run_judge --judge groq   --item-set flores_devtest --n 200
python -m src.judge.run_judge --judge groq   --item-set diagnostic

# Export blind sheets (50/dir) + Round-3 conflict queue for Shahem & İbrahim
python -m src.judge.export_review_queue --item-set flores_devtest --n 50 --annotators shahem ibrahim
```

### 4. Reliability, Kappa & Validation
```bash
python -m src.judge.reliability
python -m scripts.validate judge outputs/evals/judge_*.jsonl
python -m pytest -q
```
Re-run `python -m src.judge.reliability` once `outputs/evals/human_eval_ar.jsonl` and
`outputs/evals/human_eval_ru.jsonl` are merged to populate Human–Human and Human–Judge $\kappa$.
