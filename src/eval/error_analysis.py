"""Error-analysis miner: finds showcase candidates and builds the error tables.

    python -m src.eval.error_analysis
    python -m src.eval.error_analysis --top 25 --md-examples 5 --hide-flores-text

Inputs (only the first is required; everything else is used when present):
  outputs/evals/segment_scores.jsonl      from run_auto_metrics (sentence BLEU/chrF++, flags)
  outputs/predictions/*.jsonl             prediction text and pivot_en
  outputs/evals/judge_*.jsonl             judge records (Tuğra)
  outputs/evals/human_eval_*.jsonl        bilingual annotations (Shahem / İbrahim)
  outputs/evals/diagnostics_items.jsonl   from run_diagnostics (pass/fail per item)
  outputs/evals/auto_metrics.json         corpus scores + CIs for the direction table

Evidence used (all in the candidates JSON, so every claim can be traced):
  judge   only "reliable" verdicts: round-2 position-consistent, no round-3 conflict, verdict A/B
  human   verdict A/B; error_span/type/severity belong to the LOSING candidate
  diag    pass/fail from the diagnostic runner

Outputs
  outputs/evals/error_analysis_candidates.json   top-N per showcase type, with evidence
  docs/error_analysis.md                         only the <!-- AUTO:BEGIN x --> ... <!-- AUTO:END x -->
                                                 blocks are rewritten; your commentary outside
                                                 them is kept on every rerun
"""
import argparse
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import DIRECTIONS, EVALS, ITEM_SETS, PRED, ROOT, split_direction  # noqa: E402
from src.common.io import read_jsonl, write_json  # noqa: E402

DOC = ROOT / "docs" / "error_analysis.md"
HIGH_Q, LOW_Q = 0.75, 0.25     # sentence chrF++ quantiles within (item_set, direction)
PIVOT_GAP = 10.0               # chrF++ points: direct - pivot gap that counts as weak evidence
W = {"human_major": 3, "human_minor": 2, "human_win": 3, "diag": 2, "judge": 1, "gap": 1}
SECTIONS = ["inputs", "asymmetry", "errors", "fluent", "paraphrase", "pivot"]


# ---------------------------------------------------------------- loading
def _maybe(paths):
    rows = []
    for p in paths:
        if Path(p).exists():
            rows += read_jsonl(p)
    return rows


def load_texts(item_sets):
    data = {}
    for s in item_sets:
        p = ITEM_SETS.get(s)
        if p and p.exists():
            data[s] = {r["id"]: r for r in read_jsonl(p)}
    return data


def reliable_winner(j: dict) -> str | None:
    """Return 'A'/'B' if the judge record is a reliable decisive verdict, else None."""
    if not j["round2_swapped"]["position_consistent"] or j["round3_with_ref"]["conflict_with_blind"]:
        return None
    v = j["round3_with_ref"]["verdict"]
    return v if v in ("A", "B") else None


def build(seg_rows, preds, judges, humans, diag_items):
    segs = {}
    for r in seg_rows:
        k = (r["item_set"], r["direction"], r["id"], r["system"])
        segs[k] = {**r, "chrf": r["sent_chrf++"], "bleu": r["sent_bleu"], "prediction": None, "pivot_en": None,
                   "judge_wins": 0, "judge_losses": 0, "human_wins": 0, "human_losses": 0,
                   "human_errors": [], "diag_pass": None}
    for p in preds:
        k = (p["item_set"], p["direction"], p["id"], p["system"])
        if k in segs:
            segs[k]["prediction"], segs[k]["pivot_en"] = p["prediction"], p.get("pivot_en")

    pair_votes = defaultdict(Counter)       # (item_set, dir, id) -> Counter(system -> votes)
    pair_systems = defaultdict(set)
    for j in judges:
        w = reliable_winner(j)
        base = (j["item_set"], j["direction"], j["id"])
        pair_systems[base] |= {j["system_A"], j["system_B"]}
        if not w:
            continue
        win = j["system_A"] if w == "A" else j["system_B"]
        lose = j["system_B"] if w == "A" else j["system_A"]
        pair_votes[base][win] += 1
        if base + (win,) in segs:
            segs[base + (win,)]["judge_wins"] += 1
        if base + (lose,) in segs:
            segs[base + (lose,)]["judge_losses"] += 1

    human_pairs = defaultdict(Counter)
    for h in humans:
        if h["verdict"] not in ("A", "B"):
            continue
        base = (h["item_set"], h["direction"], h["id"])
        win = h["system_A"] if h["verdict"] == "A" else h["system_B"]
        lose = h["system_B"] if h["verdict"] == "A" else h["system_A"]
        human_pairs[base][win] += 1
        if base + (win,) in segs:
            segs[base + (win,)]["human_wins"] += 1
        if base + (lose,) in segs:
            s = segs[base + (lose,)]
            s["human_losses"] += 1
            if h.get("error_type"):
                s["human_errors"].append({k: h.get(k) for k in ("annotator", "error_type", "severity", "error_span", "note")})

    for d in diag_items:
        k = ("diagnostic", d["direction"], d["id"], d["system"])
        if k in segs:
            segs[k]["diag_pass"] = d["pass"]
    return segs, pair_votes, human_pairs


def pair_winner(base, pair_votes, human_pairs):
    """Human majority first, then reliable-judge majority. None if tied/absent."""
    for votes, src in ((human_pairs.get(base), "human"), (pair_votes.get(base), "judge")):
        if votes:
            top = votes.most_common(2)
            if len(top) == 1 or top[0][1] > top[1][1]:
                return top[0][0], src
    return None, None


def quantiles(segs):
    by = defaultdict(list)
    for (s, d, _, _), v in segs.items():
        by[(s, d)].append(v["chrf"])
    q = {}
    for k, xs in by.items():
        xs = sorted(xs)
        if len(xs) >= 4:
            qs = statistics.quantiles(xs, n=100, method="inclusive")
            q[k] = (qs[int(LOW_Q * 100) - 1], qs[int(HIGH_Q * 100) - 1])
        else:
            q[k] = (min(xs), max(xs))
    return q


# ---------------------------------------------------------------- miners
def _failure_evidence(s):
    ev = []
    if s["diag_pass"] is False:
        ev.append(("diagnostic_fail", W["diag"]))
    for e in s["human_errors"]:
        ev.append((f"human_{e.get('severity') or 'minor'}:{e.get('error_type')}",
                   W["human_major"] if e.get("severity") == "major" else W["human_minor"]))
    if s["human_losses"] and not s["human_errors"]:
        ev.append(("human_loss", W["human_minor"]))
    if s["judge_losses"] > s["judge_wins"]:
        ev.append((f"judge_loss x{s['judge_losses'] - s['judge_wins']}", W["judge"] * (s["judge_losses"] - s["judge_wins"])))
    return ev


def _approval_evidence(s):
    ev = []
    if s["diag_pass"] is True:
        ev.append(("diagnostic_pass", W["diag"] / 2))
    if s["human_wins"] > s["human_losses"]:
        ev.append(("human_win", W["human_win"]))
    if s["judge_wins"] > s["judge_losses"]:
        ev.append((f"judge_win x{s['judge_wins'] - s['judge_losses']}", W["judge"] * (s["judge_wins"] - s["judge_losses"])))
    return ev


def mine_metric_disagreements(segs, pair_votes, human_pairs):
    """Pairs where the human/judge winner has LOWER sentence chrF++ than the loser."""
    out = []
    for base in set(pair_votes) | set(human_pairs):
        win, src = pair_winner(base, pair_votes, human_pairs)
        if not win:
            continue
        losers = [k for k in segs if k[:3] == base and k[3] != win]
        if base + (win,) not in segs:
            continue
        w = segs[base + (win,)]
        for lk in losers:
            l = segs[lk]
            if l["chrf"] > w["chrf"]:
                out.append({"base": base, "winner": win, "loser": lk[3], "decided_by": src,
                            "gap": round(l["chrf"] - w["chrf"], 2)})
    return sorted(out, key=lambda x: -x["gap"])


def _row(s, data, reason, ev, score, extra=None):
    item = data.get(s["item_set"], {}).get(s["id"], {})
    src, tgt = split_direction(s["direction"])
    return {"item_set": s["item_set"], "direction": s["direction"], "id": s["id"], "system": s["system"],
            "reason": reason, "evidence": [e for e, _ in ev], "score": round(score, 3),
            "sent_chrf++": s["chrf"], "sent_bleu": s["bleu"], "source": item.get(src),
            "reference": item.get(tgt), "prediction": s["prediction"], "pivot_en": s["pivot_en"],
            "human_errors": s["human_errors"], "flags": s.get("flags", []), **(extra or {})}


def mine_fluent_failures(segs, q, disagreements, data, top):
    cands = {}
    for k, s in segs.items():
        ev = _failure_evidence(s)
        if ev and s["chrf"] >= q[(k[0], k[1])][1]:
            cands[k] = _row(s, data, "high_chrF_but_failed", ev, sum(w for _, w in ev) + s["chrf"] / 100)
    for d in disagreements:
        k = d["base"] + (d["loser"],)
        s = segs[k]
        ev = _failure_evidence(s) or [(f"{d['decided_by']}_prefers_{d['winner']}", 1)]
        row = _row(s, data, "metric_prefers_loser", ev, sum(w for _, w in ev) + d["gap"] / 20,
                   {"beaten_by": d["winner"], "chrf_gap_over_winner": d["gap"]})
        if k not in cands or row["score"] > cands[k]["score"]:
            cands[k] = row
    return sorted(cands.values(), key=lambda r: (-r["score"], -r["sent_chrf++"]))[:top]


def mine_good_paraphrases(segs, q, disagreements, data, top):
    cands = {}
    for k, s in segs.items():
        ev = _approval_evidence(s)
        if ev and s["chrf"] <= q[(k[0], k[1])][0] and not any(f in ("empty", "wrong_script", "source_copy",
                                                                    "repetition_loop") for f in s.get("flags", [])):
            cands[k] = _row(s, data, "low_chrF_but_approved", ev, sum(w for _, w in ev) + (100 - s["chrf"]) / 100)
    for d in disagreements:
        k = d["base"] + (d["winner"],)
        s = segs[k]
        ev = _approval_evidence(s) or [(f"{d['decided_by']}_win", 1)]
        row = _row(s, data, "metric_prefers_loser", ev, sum(w for _, w in ev) + d["gap"] / 20,
                   {"beat": d["loser"], "chrf_gap_to_loser": d["gap"]})
        if k not in cands or row["score"] > cands[k]["score"]:
            cands[k] = row
    return sorted(cands.values(), key=lambda r: (-r["score"], r["sent_chrf++"]))[:top]


_CAP = re.compile(r"\b[А-ЯЁ][а-яё]{2,}")


def _entities(text):
    if not text:
        return set()
    toks = _CAP.findall(text)
    first = text.split()[0] if text.split() else ""
    return {t for t in toks if not first.startswith(t)}


def mine_pivot_loss(segs, pair_votes, human_pairs, data, direct, pivot, top):
    out = []
    for (iset, d, iid, sysname), s_dir in segs.items():
        if sysname != direct or (iset, d, iid, pivot) not in segs:
            continue
        s_piv = segs[(iset, d, iid, pivot)]
        base = (iset, d, iid)
        ev = []
        if human_pairs.get(base, Counter())[direct] > human_pairs.get(base, Counter())[pivot]:
            ev.append(("human_prefers_direct", W["human_win"]))
        if pair_votes.get(base, Counter())[direct] > pair_votes.get(base, Counter())[pivot]:
            ev.append(("judge_prefers_direct", 2))
        if s_dir["diag_pass"] is True and s_piv["diag_pass"] is False:
            ev.append(("diagnostic: direct pass, pivot fail", W["diag"]))
        gap = s_dir["chrf"] - s_piv["chrf"]
        if gap >= PIVOT_GAP:
            ev.append((f"chrF++ gap {gap:.1f}", W["gap"]))
        if not ev:
            continue
        item = data.get(iset, {}).get(iid, {})
        src, tgt = split_direction(d)
        lost = []
        if tgt == "ru":
            ref_e = _entities(item.get(tgt))
            lost = sorted((ref_e & _entities(s_dir["prediction"])) - _entities(s_piv["prediction"]))
            if lost:
                ev.append((f"names kept by direct, lost by pivot: {', '.join(lost)}", 1))
        out.append({"item_set": iset, "direction": d, "id": iid, "evidence": [e for e, _ in ev],
                    "score": round(sum(w for _, w in ev) + max(gap, 0) / 100, 3),
                    "source": item.get(src), "reference": item.get(tgt),
                    "direct": s_dir["prediction"], "pivot_en": s_piv["pivot_en"], "pivot": s_piv["prediction"],
                    "chrf_direct": s_dir["chrf"], "chrf_pivot": s_piv["chrf"],
                    "pivot_human_errors": s_piv["human_errors"], "names_lost": lost})
    return sorted(out, key=lambda r: -r["score"])[:top]


def direction_asymmetry(segs, judges, diag_items, humans, auto_metrics, direct, pivot):
    res = {"corpus": {}, "judge": {}, "diagnostic": {}, "human": {}}
    if auto_metrics:
        sets = defaultdict(dict)
        for key, r in auto_metrics["results"].items():
            iset, d = key.split("|")
            sets[iset][d] = r
        for iset, per in sets.items():
            if not all(d in per for d in DIRECTIONS):
                continue
            entry = {}
            for d in DIRECTIONS:
                r = per[d]
                metrics = [m for m in next(iter(r["systems"].values())) if m.startswith(("bleu", "chrf"))]
                entry[d] = {"systems": {s: {m: e[m] for m in metrics} for s, e in r["systems"].items()
                                        if not e["status"]["broken"]},
                            "pairwise": [p for p in r["pairwise"] if {p["A"], p["B"]} == {direct, pivot}]}
            winners = {}
            for d in DIRECTIONS:
                sysd = entry[d]["systems"]
                if direct in sysd and pivot in sysd:
                    winners[d] = direct if sysd[direct]["chrf++"]["score"] >= sysd[pivot]["chrf++"]["score"] else pivot
            entry["chrf_winner"] = winners
            entry["winner_flips"] = len(set(winners.values())) > 1 if len(winners) == 2 else None
            res["corpus"][iset] = entry
    else:  # fallback: mean sentence chrF++
        acc = defaultdict(list)
        for (iset, d, _, s), v in segs.items():
            acc[(iset, d, s)].append(v["chrf"])
        for (iset, d, s), xs in acc.items():
            res["corpus"].setdefault(iset, {}).setdefault(d, {}).setdefault("systems", {})[s] = {
                "mean_sent_chrf++": round(statistics.mean(xs), 2)}
    for j in judges:
        if {j["system_A"], j["system_B"]} != {direct, pivot}:
            continue
        w = reliable_winner(j)
        c = res["judge"].setdefault(f"{j['judge_model']} ({j['item_set']})", {}).setdefault(j["direction"], Counter())
        c["records"] += 1
        if w:
            c[j["system_A"] if w == "A" else j["system_B"]] += 1
        else:
            c["unreliable_or_tie"] += 1
    res["judge"] = {jm: {d: dict(c) for d, c in per.items()} for jm, per in res["judge"].items()}
    for r in diag_items:
        if r["pass"] is None:
            continue
        c = res["diagnostic"].setdefault(r["direction"], {}).setdefault(r["system"], [0, 0])
        c[0] += r["pass"]
        c[1] += 1
    for h in humans:
        c = res["human"].setdefault(h["direction"], Counter())
        if h["verdict"] in ("A", "B"):
            c[h["system_A"] if h["verdict"] == "A" else h["system_B"]] += 1
        else:
            c[h["verdict"]] += 1
    res["human"] = {d: dict(c) for d, c in res["human"].items()}
    return res


def error_tables(humans):
    overall = defaultdict(Counter)                 # error_type -> Counter(severity)
    by_cell = defaultdict(lambda: defaultdict(Counter))  # (direction, losing system) -> type -> sev
    examples = defaultdict(list)
    for h in humans:
        if not h.get("error_type") or h["verdict"] not in ("A", "B"):
            continue
        lose = h["system_B"] if h["verdict"] == "A" else h["system_A"]
        sev = h.get("severity") or "unrated"
        overall[h["error_type"]][sev] += 1
        by_cell[(h["direction"], lose)][h["error_type"]][sev] += 1
        if len(examples[h["error_type"]]) < 3:
            examples[h["error_type"]].append({"id": h["id"], "direction": h["direction"], "system": lose,
                                              "severity": sev, "span": h.get("error_span"),
                                              "note": h.get("note"), "annotator": h.get("annotator")})
    return ({t: dict(c) for t, c in overall.items()},
            {f"{d}|{s}": {t: dict(c) for t, c in per.items()} for (d, s), per in by_cell.items()},
            dict(examples))


# ---------------------------------------------------------------- markdown
def _t(x, n=160, hide=False, item_set=""):
    if hide and item_set.startswith("flores"):
        return "_[FLORES text hidden]_"
    if x is None:
        return "–"
    x = str(x).replace("|", "\\|").replace("\n", " ")
    return x if len(x) <= n else x[:n - 1] + "…"


def render_blocks(c, inputs, top_md, hide):
    B = {}
    B["inputs"] = "\n".join([f"- `{k}`: {v}" for k, v in inputs.items()])

    L = []
    for iset, e in c["asymmetry"]["corpus"].items():
        L.append(f"**{iset}**\n")
        if "chrf_winner" in e:
            L += ["| system | " + " | ".join(f"{d} chrF++ [95% CI]" for d in DIRECTIONS) + " | " +
                  " | ".join(f"{d} BLEU" for d in DIRECTIONS) + " |", "|---|---|---|---|---|"]
            systems = sorted(set().union(*(e[d]["systems"] for d in DIRECTIONS)))
            for s in systems:
                cells = []
                for d in DIRECTIONS:
                    m = e[d]["systems"].get(s, {}).get("chrf++")
                    cells.append(f"{m['score']:.2f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]" if m else "–")
                for d in DIRECTIONS:
                    bk = next((k for k in e[d]["systems"].get(s, {}) if k.startswith("bleu")), None)
                    cells.append(f"{e[d]['systems'][s][bk]['score']:.2f}" if bk else "–")
                L.append(f"| {s} | " + " | ".join(cells) + " |")
            for d in DIRECTIONS:
                for p in e[d]["pairwise"]:
                    if p["metric"] == "chrf++":
                        L.append(f"\n{d}: {p['B']} − {p['A']} = {p['delta_b_minus_a']:+.2f} chrF++ "
                                 f"(95% CI {p['delta_ci']}, p = {p['p_value']})")
            L.append(f"\nchrF++ winner per direction: {e['chrf_winner']} → "
                     f"**{'winner flips' if e['winner_flips'] else 'same winner'}** when the direction is reversed.\n")
        else:
            L.append("_auto_metrics.json missing: mean sentence chrF++ shown_\n")
            for d, v in e.items():
                L.append(f"- {d}: " + ", ".join(f"{s} {x['mean_sent_chrf++']}" for s, x in v["systems"].items()))
    if c["asymmetry"]["judge"]:
        L += ["\n**Judge (reliable verdicts only)**\n", "| judge | direction | records | " + " | ".join(
            sorted({k for per in c['asymmetry']['judge'].values() for v in per.values() for k in v} - {"records"})) + " |"]
        keys = sorted({k for per in c["asymmetry"]["judge"].values() for v in per.values() for k in v} - {"records"})
        L.append("|---|---|---|" + "---|" * len(keys))
        for jm, per in c["asymmetry"]["judge"].items():
            for d, v in per.items():
                L.append(f"| {jm} | {d} | {v.get('records', 0)} | " + " | ".join(str(v.get(k, 0)) for k in keys) + " |")
    if c["asymmetry"]["diagnostic"]:
        L.append("\n**Diagnostic pass rate**\n")
        for d, per in c["asymmetry"]["diagnostic"].items():
            L.append(f"- {d}: " + ", ".join(f"{s} {k}/{n} ({100 * k / n:.0f}%)" for s, (k, n) in per.items()))
    if c["asymmetry"]["human"]:
        L.append("\n**Human verdicts**\n")
        for d, v in c["asymmetry"]["human"].items():
            L.append(f"- {d}: " + ", ".join(f"{k} {n}" for k, n in v.items()))
    B["asymmetry"] = "\n".join(L) or "_no data yet_"

    overall, cells, examples = c["error_tables"]
    if overall:
        sevs = sorted({s for v in overall.values() for s in v})
        L = ["| error_type | " + " | ".join(sevs) + " | total |", "|---|" + "---|" * (len(sevs) + 1)]
        for t, v in sorted(overall.items(), key=lambda x: -sum(x[1].values())):
            L.append(f"| {t} | " + " | ".join(str(v.get(s, 0)) for s in sevs) + f" | {sum(v.values())} |")
        cols = sorted(cells)
        L += ["", "By direction and losing system (major/minor):", "",
              "| error_type | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for t in sorted(overall):
            L.append(f"| {t} | " + " | ".join(
                f"{cells[cl].get(t, {}).get('major', 0)}/{cells[cl].get(t, {}).get('minor', 0)}" for cl in cols) + " |")
        L += ["", "Examples (span in the losing output):", ""]
        for t, exs in examples.items():
            for e in exs[:2]:
                L.append(f"- **{t}** ({e['severity']}) {e['direction']} {e['system']} `{e['id']}`: "
                         f"“{_t(e['span'], 80)}” — {_t(e['note'], 120)}")
        B["errors"] = "\n".join(L)
    else:
        B["errors"] = "_No human annotations with error_type yet (outputs/evals/human_eval_*.jsonl)._"

    def table(rows, kind):
        if not rows:
            return "_No candidates yet: needs judge, human or diagnostic evidence._"
        L = []
        for r in rows[:top_md]:
            L.append(f"**{r['direction']} · {r.get('system', 'direct vs pivot')} · `{r['id']}`** — score {r['score']} — "
                     f"evidence: {', '.join(r['evidence'])}\n")
            L.append("| | text | chrF++ |")
            L.append("|---|---|---|")
            hide_it = r["item_set"]
            L.append(f"| source | {_t(r['source'], hide=hide, item_set=hide_it)} | |")
            L.append(f"| reference | {_t(r['reference'], hide=hide, item_set=hide_it)} | |")
            if kind == "pivot":
                L.append(f"| direct | {_t(r['direct'])} | {r['chrf_direct']} |")
                L.append(f"| pivot (English hop) | {_t(r['pivot_en'])} | |")
                L.append(f"| pivot | {_t(r['pivot'])} | {r['chrf_pivot']} |")
            else:
                if r.get("pivot_en"):
                    L.append(f"| English hop | {_t(r['pivot_en'])} | |")
                L.append(f"| {r['system']} | {_t(r['prediction'])} | {r['sent_chrf++']} |")
            L.append("")
        return "\n".join(L)

    B["fluent"] = table(c["fluent_failures"], "seg")
    B["paraphrase"] = table(c["good_paraphrases"], "seg")
    B["pivot"] = table(c["pivot_loss"], "pivot")
    return B


TEMPLATE = """# Error analysis

Auto-generated blocks are rebuilt by `python -m src.eval.error_analysis`; write commentary
OUTSIDE the AUTO markers. Rubric: week 11 slide 22 (source evidence, candidate problem,
error type, severity; major = changes who did what, when, or whether it happened).

## Inputs used
{inputs}

## 1. Direction asymmetry (does reversing the direction change the winner?)
{asymmetry}

_Commentary:_

## 2. Span-level errors by type and severity (human annotations)
{errors}

_Commentary:_

## 3. Fluent failures (high BLEU/chrF++, but wrong)
{fluent}

_Pick one for slide 4 and explain the error in one sentence:_

## 4. Good paraphrases (low BLEU/chrF++, but correct)
{paraphrase}

_Pick one for slide 4:_

## 5. Pivot loss (direct right, English pivot wrong)
{pivot}

_Pivot trace for slides (where in the English hop is the gender/name lost?):_
"""


def _wrap(name, body):
    return f"<!-- AUTO:BEGIN {name} -->\n{body}\n<!-- AUTO:END {name} -->"


def write_doc(path: Path, blocks: dict) -> str:
    if path.exists() and "<!-- AUTO:BEGIN" in path.read_text(encoding="utf-8"):
        text = path.read_text(encoding="utf-8")
        for name, body in blocks.items():
            pat = re.compile(rf"<!-- AUTO:BEGIN {name} -->.*?<!-- AUTO:END {name} -->", re.DOTALL)
            if pat.search(text):
                text = pat.sub(lambda _: _wrap(name, body), text)
            else:
                text += f"\n\n{_wrap(name, body)}\n"
        mode = "updated AUTO blocks"
    else:
        if path.exists():
            path.with_suffix(".md.bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        text = TEMPLATE.format(**{k: _wrap(k, v) for k, v in blocks.items()})
        mode = "created from template"
    path.write_text(text, encoding="utf-8")
    return mode


# ---------------------------------------------------------------- main
def run(evals: Path, pred_dir: Path, doc: Path, top: int, top_md: int, hide: bool, direct: str, pivot: str):
    seg_path = evals / "segment_scores.jsonl"
    if not seg_path.exists():
        raise SystemExit(f"{seg_path} missing: run `python -m src.eval.run_auto_metrics` first")
    judge_files = sorted(evals.glob("judge_*.jsonl"))
    human_files = sorted(evals.glob("human_eval_*.jsonl"))
    seg_rows = read_jsonl(seg_path)
    preds = _maybe(sorted(pred_dir.glob("*.jsonl")))
    judges, humans = _maybe(judge_files), _maybe(human_files)
    diag_items = _maybe([evals / "diagnostics_items.jsonl"])
    am_path = evals / "auto_metrics.json"
    import json
    auto_metrics = json.loads(am_path.read_text(encoding="utf-8")) if am_path.exists() else None

    data = load_texts({r["item_set"] for r in seg_rows})
    segs, pair_votes, human_pairs = build(seg_rows, preds, judges, humans, diag_items)
    q = quantiles(segs)
    dis = mine_metric_disagreements(segs, pair_votes, human_pairs)
    cands = {
        "thresholds": {"high_chrf_quantile": HIGH_Q, "low_chrf_quantile": LOW_Q, "pivot_gap": PIVOT_GAP,
                       "per_group_chrf_cutoffs": {f"{k[0]}|{k[1]}": [round(v[0], 2), round(v[1], 2)] for k, v in q.items()}},
        "metric_disagreements": len(dis),
        "fluent_failures": mine_fluent_failures(segs, q, dis, data, top),
        "good_paraphrases": mine_good_paraphrases(segs, q, dis, data, top),
        "pivot_loss": mine_pivot_loss(segs, pair_votes, human_pairs, data, direct, pivot, top),
        "asymmetry": direction_asymmetry(segs, judges, diag_items, humans, auto_metrics, direct, pivot),
        "error_tables": error_tables(humans),
    }
    inputs = {"segment_scores.jsonl": f"{len(seg_rows)} rows",
              "predictions": f"{len(preds)} rows", "judge files": [p.name for p in judge_files] or "none yet",
              "human files": [p.name for p in human_files] or "none yet",
              "diagnostics_items.jsonl": f"{len(diag_items)} rows" if diag_items else "none yet",
              "auto_metrics.json": "yes" if auto_metrics else "no",
              "metric-vs-judge/human disagreements found": len(dis)}
    write_json(evals / "error_analysis_candidates.json", cands)
    mode = write_doc(doc, render_blocks(cands, inputs, top_md, hide))
    return cands, mode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=Path, default=EVALS)
    ap.add_argument("--pred-dir", type=Path, default=PRED)
    ap.add_argument("--doc", type=Path, default=DOC)
    ap.add_argument("--top", type=int, default=25, help="candidates kept in the JSON")
    ap.add_argument("--md-examples", type=int, default=5, help="candidates shown per section in the .md")
    ap.add_argument("--hide-flores-text", action="store_true",
                    help="replace FLORES source/reference text in the .md (FLORES+ terms: no re-hosting)")
    ap.add_argument("--direct", default="nllb_direct")
    ap.add_argument("--pivot", default="nllb_pivot")
    a = ap.parse_args(argv)
    c, mode = run(a.evals, a.pred_dir, a.doc, a.top, a.md_examples, a.hide_flores_text, a.direct, a.pivot)
    print(f"{a.doc}: {mode}")
    print(f"fluent failures: {len(c['fluent_failures'])} | good paraphrases: {len(c['good_paraphrases'])} | "
          f"pivot-loss: {len(c['pivot_loss'])} | metric disagreements: {c['metric_disagreements']} | "
          f"error types: {len(c['error_tables'][0])}")


if __name__ == "__main__":
    main()
