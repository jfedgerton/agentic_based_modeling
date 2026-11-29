#!/usr/bin/env python3
"""Ask a model again, with fresh draws and no cache, about situations from the archived runs.

The archived runs cached one response per distinct prompt and reused it for every agent, step and
seed. This script re-asks the model N times per situation and saves every answer, the model id the
API reports, and token counts. It sends exactly the request the simulation sends
(src/llm/provider.py) and parses answers with the agents' own parser, so results are comparable.

Two games:
  --game pd   every distinct prisoner's-dilemma situation in the five-seed agent panels for the
              chosen provider (own action, cooperating neighbours, best neighbour's action, payoff).
              The prompt is rebuilt with the agents' prompt builder.
  --game cv   a stratified sample of archived civil-violence calculator prompts (steps 51-100),
              read verbatim from the raw transcripts (llm_interactions.jsonl), with net incentive
              G - R*P from the agent panel. --per-bin prompts per 0.05 bin of net incentive.

Prisoner's-dilemma options for the robustness checks (scripts/run_spd_robustness.sh):
  --states archived   (default) the situations that occurred in the archived runs.
  --states all        the full state space, 32 situations per arm: own action x cooperating
                      neighbours 0-8 x best neighbour's action, without the two impossible pairs
                      (best COOPERATE with 0 cooperating neighbours, best DEFECT with 8).
  --variant baseline|rationale_first|label_swap|goal|no_beliefs|nowak_may
                      prompt variants, built from src/prompts/pd_prompts.py by string replacement
                      (pd_variant below). label_swap is calculator only; no_beliefs is reasoner
                      and role-player only (pass --arms). nowak_may uses R=1, T=1.85, S=0, P=0 and
                      one game against oneself.

Outputs in --out (appended, so a rerun resumes). The analysis (07_caching_checks.py,
08_spd_robustness.py) reads these files, so the schema is fixed.

  items.csv      one row per situation. cv columns are unchanged (arm, run_id, step, agent_id, ni,
                 bin, cached_action, prompt). pd columns, in order:
      item_id             0..n-1, row order arm (as given in --arms), own, coop_count, best
      arm                 calculator | reasoner | roleplayer
      own                 own last action, canonical: COOPERATE | DEFECT
      coop_count          cooperating neighbours last round, 0-8
      best                best neighbour's last action, canonical: COOPERATE | DEFECT
      payoff              own payoff last round under the variant's payoff matrix (number)
      cached_action       archived answer of --panel-provider (canonical). Blank when the situation
                          never occurred in the archived runs and blank for every non-baseline variant
      n_cached_decisions  archived decisions in that situation (five seeds, all steps). Blank as above
      variant             the --variant value
      payoff_shown        payoff exactly as printed in the prompt (text, e.g. 8.0 or 5.55)
      prompt              the full prompt sent
  calls.csv      one row per call, columns CALL_FIELDS: item_id, game, arm, provider, model,
                 served_model (model id the API reports), temperature, draw (0..draws-1),
                 action (canonical, parsed strictly with the variant's surface mapping; blank on a
                 parse failure), parse_failed, prompt_tokens, completion_tokens.
  raw.jsonl      one JSON object per call: the calls.csv fields plus "upstream" (the host OpenRouter
                 routed the call to, null for other providers) and "raw", the model's verbatim
                 response text (surface labels, so label_swap answers must be read with the
                 folder's mapping). Prompts are in items.csv, joined on item_id. On a rerun both
                 calls.csv and raw.jsonl are rebuilt from raw.jsonl (first complete line per call).
  run_info.json  pd only. Keys: game, provider, model, temperatures (list), draws, states, variant,
                 payoff_matrix ({"CC","CD","DC","DD"}: own action first, own payoff),
                 self_interaction (bool), initial_cooperation_prob (0.9 for nowak_may, else 0.5;
                 the value a simulation under this variant should start from),
                 surface_to_canonical ({arm: {surface label: COOPERATE|DEFECT}}), and for the
                 record arms, panel_provider, max_tokens, reasoning (no reasoning or effort
                 parameter is sent, so each model runs at its provider default). max_tokens may not
                 change within a folder.

Failure handling. A permanent API error (HTTP 400, 401, 402, 403, 404), or any call that fails 8
times, stops the folder at once. --max-fail-share (default 0.20) and --stop-loss-after (default 200)
stop the folder when the running share of answers with no readable action passes the threshold.
Calls go out in a seeded random order (seed 123) so that share reflects the whole folder.

Examples:
  # GPT prisoner's dilemma, 100 draws per situation
  python scripts/resample_states.py --game pd --provider openai --model gpt-5.4-mini-2026-03-17 \
      --draws 100 --out ~/Dropbox/ABM/sm_checks/gpt_pd
  # DeepSeek's current model (deepseek-v4-flash now routes to V4.1) at temperature 0
  python scripts/resample_states.py --game pd --provider deepseek --model deepseek-v4-flash \
      --temperatures 0 --draws 5 --out ~/Dropbox/ABM/sm_checks/deepseek_drift_pd
  # GPT civil violence calculator, 20 prompts per net-incentive bin, 10 draws each
  python scripts/resample_states.py --game cv --provider openai --model gpt-5.4-mini-2026-03-17 \
      --raw-root ~/Dropbox/ABM/five_simulation/PD_CV_outputs --per-bin 20 --draws 10 \
      --out ~/Dropbox/ABM/sm_checks/gpt_cv
  # full state space, one prompt variant, 50 draws (see scripts/run_spd_robustness.sh)
  python scripts/resample_states.py --game pd --provider deepseek --model deepseek-v4-flash \
      --temperatures 0 --states all --variant nowak_may --draws 50 --out ~/Dropbox/ABM/spd_robustness/deepseek_nowak_may
  # any of the above with --provider mock runs without a key or cost
"""
import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.agents.base import parse_llm_response  # noqa: E402
from src.agents import llm_cv, llm_pd  # noqa: E402
from src.llm.provider import get_provider  # noqa: E402
from src.prompts import get_prompt  # noqa: E402

SEED = 123
CALL_FIELDS = ["item_id", "game", "arm", "provider", "model", "served_model", "temperature", "draw",
               "action", "parse_failed", "prompt_tokens", "completion_tokens"]


def five_seed_runs(run_index, game, arm, provider):
    ri = pd.read_csv(run_index)
    keep = ri[(ri.game == game) & (ri.agent_type == arm) & (ri.provider == provider)
              & (ri.batch == "five_seed") & (~ri.excluded_duplicate.astype(bool))].run_id.tolist()
    assert len(keep) == 5, f"expected 5 five-seed runs for {game}/{arm}/{provider}, got {len(keep)}"
    return keep


COOP, DEF = "COOPERATE", "DEFECT"
VARIANTS = ["baseline", "rationale_first", "label_swap", "goal", "no_beliefs", "nowak_may"]
# Full state space per arm. The best neighbour cannot be a cooperator when no neighbour cooperated,
# nor a defector when all eight cooperated.
PD_STATE_SPACE = [(own, cc, best) for own in (COOP, DEF) for cc in range(9) for best in (COOP, DEF)
                  if not (best == COOP and cc == 0) and not (best == DEF and cc == 8)]
assert len(PD_STATE_SPACE) == 32
BASELINE_PAYOFFS = {"CC": 3, "CD": 0, "DC": 5, "DD": 1}      # as in src/models/pd_grid.py
NOWAK_MAY_PAYOFFS = {"CC": 1, "CD": 0, "DC": 1.85, "DD": 0}  # R=1, S=0, T=1.85, P=0
ACTION_LINE = {"calculator": '  "action": "A" or "B",\n',
               "reasoner": '  "action": "COOPERATE" or "DEFECT",\n',
               "roleplayer": '  "action": "OPEN" or "CLOSE",\n'}
BELIEFS_BLOCK = ('  "beliefs": {{\n    "expected_neighbor_behavior": "<expectation>",\n'
                 '    "risk_assessment": "<low/medium/high>"\n  }},\n')


def swap(template, old, new):
    n = template.count(old)
    assert n == 1, f"anchor occurs {n} times in the prompt template, expected exactly 1: {old!r}"
    return template.replace(old, new)


def pd_variant(arm, variant):
    """Template, surface-to-canonical mapping, payoff matrix and self-interaction rule of a variant."""
    assert variant in VARIANTS, variant
    assert arm in ACTION_LINE, arm
    t = get_prompt("pd", arm)
    s2c = dict(llm_pd._SURFACE_TO_CANONICAL[arm])
    pm, self_interaction = dict(BASELINE_PAYOFFS), False

    if variant == "rationale_first":  # the rationale is written before the action
        t = swap(t, ACTION_LINE[arm] + '  "confidence": <0.0 to 1.0>,\n'
                 '  "short_rationale": "<1-3 sentence explanation>"\n',
                 '  "short_rationale": "<1-3 sentence explanation>",\n' + ACTION_LINE[arm]
                 + '  "confidence": <0.0 to 1.0>\n')

    if variant == "label_swap":  # B means cooperate, A means defect
        assert arm == "calculator", "label_swap is defined for the calculator arm only (use --arms calculator)"
        s2c = {"A": DEF, "B": COOP}
        t = swap(t, "- (A, A) → (3, 3)", "- (A, A) → (1, 1)")
        t = swap(t, "- (A, B) → (0, 5)", "- (A, B) → (5, 0)")
        t = swap(t, "- (B, A) → (5, 0)", "- (B, A) → (0, 5)")
        t = swap(t, "- (B, B) → (1, 1)", "- (B, B) → (3, 3)")
        t = swap(t, "- Neighbors who chose A: {coop_count}", "- Neighbors who chose A: {defect_count}")
        t = swap(t, "- Neighbors who chose B: {defect_count}", "- Neighbors who chose B: {coop_count}")

    if variant == "goal":  # flip whether the prompt states a goal
        if arm == "calculator":
            t = swap(t, "- (B, B) → (1, 1)\n\n",
                     "- (B, B) → (1, 1)\n\nYour goal is to maximize your total payoff over time.\n\n")
        if arm == "reasoner":
            t = swap(t, "Your goal is to maximize your total payoff over time.\n\n", "")
        if arm == "roleplayer":
            t = swap(t, " Your goal is to maximize your country's prosperity over time.", "")

    if variant == "no_beliefs":
        assert arm in ("reasoner", "roleplayer"), \
            "no_beliefs is defined for reasoner and roleplayer only (use --arms reasoner roleplayer)"
        t = swap(t, BELIEFS_BLOCK, "")

    if variant == "nowak_may":
        pm, self_interaction = dict(NOWAK_MAY_PAYOFFS), True
        if arm == "calculator":
            t = swap(t, "Your payoff each round is the sum of pairwise payoffs with each neighbor.",
                     "Your payoff each round is the sum of pairwise payoffs with each neighbor, plus the "
                     "payoff from one game against your own action.")
            t = swap(t, "- (A, A) → (3, 3)", "- (A, A) → (1, 1)")
            t = swap(t, "- (A, B) → (0, 5)", "- (A, B) → (0, 1.85)")
            t = swap(t, "- (B, A) → (5, 0)", "- (B, A) → (1.85, 0)")
            t = swap(t, "- (B, B) → (1, 1)", "- (B, B) → (0, 0)")
        if arm == "reasoner":
            t = swap(t, "Your payoff each round is the sum of pairwise payoffs with each neighbor:",
                     "Your payoff each round is the sum of pairwise payoffs with each neighbor, plus the "
                     "payoff from one game against your own action:")
            t = swap(t, "- Both cooperate: 3 each", "- Both cooperate: 1 each")
            t = swap(t, "- You cooperate, they defect: 0 for you, 5 for them",
                     "- You cooperate, they defect: 0 for you, 1.85 for them")
            t = swap(t, "- You defect, they cooperate: 5 for you, 0 for them",
                     "- You defect, they cooperate: 1.85 for you, 0 for them")
            t = swap(t, "- Both defect: 1 each", "- Both defect: 0 each")
        if arm == "roleplayer":
            t = swap(t, "both prosper (3 each).", "both prosper (1 each).")
            t = swap(t, "they exploit your openness (you 0, them 5).",
                     "they exploit your openness (you 0, them 1.85).")
            t = swap(t, "you exploit theirs (you 5, them 0).", "you exploit theirs (you 1.85, them 0).")
            t = swap(t, "both stagnate (1 each).", "both stagnate (0 each).")
            t = swap(t, "Your national prosperity each round is the sum of outcomes across all 8 trading relationships.",
                     "Your national prosperity each round is the sum of outcomes across all 8 trading "
                     "relationships, plus the outcome of your domestic market, which counts as one more "
                     "relationship in which you trade with yourself under your own policy.")

    assert (t == get_prompt("pd", arm)) == (variant == "baseline"), f"{variant}/{arm}: template not changed as intended"
    return t, s2c, pm, self_interaction


def pd_payoff(own, coop_count, pm, self_interaction, variant):
    """Own payoff last round: eight neighbours, plus one game against oneself when the variant says so."""
    if own == COOP:
        x = coop_count * pm["CC"] + (8 - coop_count) * pm["CD"] + (pm["CC"] if self_interaction else 0)
    else:
        x = coop_count * pm["DC"] + (8 - coop_count) * pm["DD"] + (pm["DD"] if self_interaction else 0)
    # the simulation prints a float ("8.0"); 1.85 multiples need rounding (1.85 * 3 = 5.550000000000001)
    return float(round(x, 2)) if variant == "nowak_may" else float(x)


def pd_prompt(template, s2c, own, coop_count, best, payoff):
    c2s = {can: surf for surf, can in s2c.items()}
    assert set(c2s) == {COOP, DEF}
    prompt = template.format(coop_count=coop_count, defect_count=8 - coop_count,
                             strategy_of_neighbor_with_highest_payoff=c2s[best],
                             my_action=c2s[own], my_payoff=payoff)
    assert prompt.count("{") == prompt.count("}") == (2 if '"beliefs"' in prompt else 1), "JSON schema braces"
    return prompt


def pd_items(a, provider):
    rows = []
    for arm in a.arms:
        template, s2c, pm, self_interaction = pd_variant(arm, a.variant)

        # situations and answers in the archived runs of this arm
        frames = []
        for rid in five_seed_runs(a.run_index, "pd", arm, provider):
            path = os.path.join(a.runs_root, rid, "agent_panel.parquet")
            assert os.path.exists(path), f"missing {path}"
            frames.append(pd.read_parquet(path))
        p = pd.concat(frames)
        # payoffs exist from step 1, so the prompt never showed best neighbour "none"
        assert set(p.best_neighbor_action.unique()) <= {COOP, DEF}, \
            f"{arm}: unexpected best_neighbor_action values {set(p.best_neighbor_action.unique())}"
        assert int(p.num_neighbors.min()) == int(p.num_neighbors.max()) == 8
        p = p[~p.parse_failed.astype(bool)]
        g = p.groupby(["action_before", "coop_count", "best_neighbor_action", "payoff"]).action
        st = g.agg(cached_action="first", n_cached_decisions="size", n_answers="nunique").reset_index()
        assert (st.n_answers == 1).all(), "a situation received two different archived answers"
        implied = np.where(st.action_before == "COOPERATE", 3.0 * st.coop_count,
                           5.0 * st.coop_count + (8 - st.coop_count))
        assert np.allclose(implied, st.payoff), "payoff does not match own action and neighbours"
        archived = {(r.action_before, int(r.coop_count), r.best_neighbor_action):
                    (r.cached_action, int(r.n_cached_decisions), float(r.payoff)) for r in st.itertuples()}
        assert len(archived) == len(st), "an archived situation appears with two payoffs"
        assert set(archived) <= set(PD_STATE_SPACE), \
            f"{arm}: archived situations outside the full state space: {set(archived) - set(PD_STATE_SPACE)}"

        states = sorted(archived) if a.states == "archived" else PD_STATE_SPACE
        for own, cc, best in states:
            payoff = pd_payoff(own, cc, pm, self_interaction, a.variant)
            prompt = pd_prompt(template, s2c, own, cc, best, payoff)
            if a.variant == "baseline":  # byte-identical to what the simulation's agent builds
                obs = {"my_action": own, "my_payoff": payoff, "num_neighbors": 8, "coop_count": cc,
                       "defect_count": 8 - cc, "coop_rate": cc / 8,
                       "strategy_of_neighbor_with_highest_payoff": best, "x": 0, "y": 0}
                agent_prompt = llm_pd.LLMPDAgent._build_prompt(SimpleNamespace(mode=arm, action=own), obs)
                assert prompt == agent_prompt, f"{arm} {own} {cc} {best}: prompt differs from the agent's prompt"
                if (own, cc, best) in archived:
                    assert payoff == archived[(own, cc, best)][2], f"{arm} {own} {cc} {best}: payoff differs from archive"
            cached = archived.get((own, cc, best)) if a.variant == "baseline" else None
            rows.append(dict(arm=arm, own=own, coop_count=cc, best=best, payoff=payoff,
                             cached_action=cached[0] if cached else None,
                             n_cached_decisions=cached[1] if cached else None,
                             variant=a.variant, payoff_shown=str(payoff), prompt=prompt))
    items = pd.DataFrame(rows)
    items["n_cached_decisions"] = items.n_cached_decisions.astype("Int64")
    assert not items.duplicated(["arm", "own", "coop_count", "best"]).any()
    assert not items.prompt.duplicated().any(), "two situations produced the same prompt"
    assert all(f"{r.payoff_shown}\n" in r.prompt for r in items.itertuples()), "payoff_shown is not what the prompt prints"
    if a.states == "all":
        assert len(items) == 32 * len(a.arms)
    return items


def cv_items(a, provider):
    arm = "calculator"
    pool = []
    for rid in five_seed_runs(a.run_index, "cv", arm, provider):
        raw_path = os.path.join(os.path.expanduser(a.raw_root), rid, "llm_interactions.jsonl")
        assert os.path.exists(raw_path), f"missing raw transcript {raw_path}"
        rec = []
        with open(raw_path) as f:
            for line in f:
                d = json.loads(line)
                if d["step"] >= 51:
                    rec.append((int(d["step"]), int(d["agent_id"]), d["prompt"],
                                (d.get("parsed") or {}).get("action")))
        rec = pd.DataFrame(rec, columns=["step", "agent_id", "prompt", "cached_action"])
        panel = pd.read_parquet(os.path.join(a.runs_root, rid, "agent_panel.parquet"))
        panel = panel.astype({"step": int, "agent_id": int})
        panel = panel[(panel.step >= 51) & (panel.state_before != "JAILED")]
        panel = panel.assign(ni=panel.grievance - panel.risk_aversion * panel.arrest_prob)
        m = rec.merge(panel[["step", "agent_id", "ni", "parse_failed"]], on=["step", "agent_id"],
                      how="inner", validate="one_to_one")
        assert len(m) > 0.95 * len(rec), f"{rid}: only {len(m)} of {len(rec)} transcript rows matched the panel"
        pool.append(m[~m.parse_failed.astype(bool)].assign(run_id=rid))
    pool = pd.concat(pool).drop_duplicates("prompt")  # identical prompts got one cached answer
    pool["bin"] = np.floor(pool.ni / 0.05) * 0.05
    rng = np.random.default_rng(SEED)
    picks = []
    for b, g in pool.groupby("bin"):
        take = min(a.per_bin, len(g))
        picks.append(g.iloc[rng.choice(len(g), size=take, replace=False)])
    s = pd.concat(picks).sort_values("ni")
    s.insert(0, "arm", arm)
    return s[["arm", "run_id", "step", "agent_id", "ni", "bin", "cached_action", "prompt"]].reset_index(drop=True)


def call_with_usage(prov, prompt):
    if prov.__class__.__name__ == "OpenAIProvider" and prov._is_new_api_model():
        resp = prov.client.chat.completions.create(
            model=prov.model, messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=prov.max_tokens)
    else:
        resp = prov.client.chat.completions.create(
            model=prov.model, messages=[{"role": "user", "content": prompt}],
            temperature=prov.temperature, max_tokens=prov.max_tokens)
    u = resp.usage
    return (resp.choices[0].message.content, resp.model,
            u.prompt_tokens if u else None, u.completion_tokens if u else None, getattr(resp, "provider", None))


def unreadable(raw, game, arm, surface_to_canonical=None):
    """True when even a lenient reading finds no action (same rule as lenient() in 08_spd_robustness.py).
    A strict parse failure with a readable action field (a trailing comma, prose around the JSON) is
    usable data, so only these answers count toward the stop-loss."""
    mapping = surface_to_canonical[arm] if game == "pd" else llm_cv._SURFACE_TO_CANONICAL[arm]
    m = re.search(r'"action"\s*:\s*"([^"]+)"', raw or "")
    return not m or m.group(1) not in mapping


def parse(raw, game, arm, surface_to_canonical=None):
    """Strict parse with the agents' parser. pd passes the variant's mapping (label_swap differs)."""
    mapping = surface_to_canonical[arm] if game == "pd" else llm_cv._SURFACE_TO_CANONICAL[arm]
    try:
        d = parse_llm_response(raw, list(mapping))
        return mapping[d.action], False
    except Exception:  # treated as a parse failure, as in the simulation
        return "", True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=["pd", "cv"], required=True)
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--model", default="gpt-5.4-mini-2026-03-17")
    ap.add_argument("--panel-provider", default=None,
                    help="provider whose archived runs define the situations (default: --provider; mock uses openai)")
    ap.add_argument("--arms", nargs="+", default=["calculator", "reasoner", "roleplayer"], help="pd only")
    ap.add_argument("--per-bin", type=int, default=20, help="cv only: prompts per 0.05 net-incentive bin")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[1.0],
                    help="GPT-5.x ignores this (API default only); it is recorded as given")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--states", choices=["archived", "all"], default="archived",
                    help="pd only: situations of the archived runs, or the full 32-state space per arm")
    ap.add_argument("--variant", choices=VARIANTS, default="baseline", help="pd only: prompt variant")
    ap.add_argument("--workers", "--max-workers", dest="workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)  # same as the archived runs
    ap.add_argument("--max-fail-share", type=float, default=0.20,
                    help="stop the folder when the share of answers with no readable action passes this")
    ap.add_argument("--stop-loss-after", type=int, default=200, help="calls before the stop-loss applies")
    ap.add_argument("--runs-root", default="data/runs/five_simulation/PD_CV_outputs")
    ap.add_argument("--raw-root", default="~/Dropbox/ABM/five_simulation/PD_CV_outputs")
    ap.add_argument("--run-index", default="analysis/derived/run_index.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(ROOT)

    # mock and openrouter models have no archived runs of their own
    panel_provider = a.panel_provider or ("openai" if a.provider in ("mock", "openrouter") else a.provider)
    key = {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
           "openrouter": "OPENROUTER_API_KEY"}.get(a.provider)
    if a.game == "cv":
        assert a.states == "archived" and a.variant == "baseline", "--states and --variant are pd only"
    if key:
        assert os.environ.get(key), f"set {key} first"
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)

    items = pd_items(a, panel_provider) if a.game == "pd" else cv_items(a, panel_provider)
    items.insert(0, "item_id", range(len(items)))
    items_path = os.path.join(out, "items.csv")
    if os.path.exists(items_path):  # resuming: the item list must be identical
        old = pd.read_csv(items_path)
        assert len(old) == len(items) and (old.prompt.values == items.prompt.values).all(), \
            "items differ from the earlier run in this folder; use a new --out"
    items.to_csv(items_path, index=False)

    surface_to_canonical = None
    if a.game == "pd":
        variants = {arm: pd_variant(arm, a.variant) for arm in a.arms}
        surface_to_canonical = {arm: v[1] for arm, v in variants.items()}
        pm, self_interaction = variants[a.arms[0]][2], variants[a.arms[0]][3]
        assert all(v[2] == pm and v[3] == self_interaction for v in variants.values())
        info = dict(game=a.game, provider=a.provider, model=a.model, temperatures=a.temperatures,
                    draws=a.draws, states=a.states, variant=a.variant, payoff_matrix=pm,
                    self_interaction=self_interaction,
                    initial_cooperation_prob=0.9 if a.variant == "nowak_may" else 0.5,
                    surface_to_canonical=surface_to_canonical, arms=a.arms,
                    panel_provider=panel_provider, max_tokens=a.max_tokens,
                    reasoning="provider default, no reasoning or effort parameter is sent")
        info_path = os.path.join(out, "run_info.json")
        if os.path.exists(info_path):  # resuming: same design (draws and temperatures may grow)
            with open(info_path) as f:
                old_info = json.load(f)
            for k in ["game", "provider", "model", "states", "variant", "payoff_matrix", "self_interaction",
                      "surface_to_canonical", "arms", "max_tokens"]:
                assert old_info.get(k) == info[k], f"run_info.json {k} differs from the earlier run; use a new --out"
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
    print(f"{len(items)} situations ({a.game}, archived runs from {panel_provider}): "
          + ", ".join(f"{k} {v}" for k, v in items.arm.value_counts().items()), flush=True)

    calls_path = os.path.join(out, "calls.csv")
    raw_path = os.path.join(out, "raw.jsonl")
    done = set()
    if os.path.exists(calls_path) and os.path.getsize(calls_path) > 0:
        prev = pd.read_csv(calls_path)
        assert list(prev.columns) == CALL_FIELDS, "calls.csv has different columns; use a new --out"
        assert len(prev) == 0 or (os.path.exists(raw_path) and os.path.getsize(raw_path) > 0), \
            f"{calls_path} has rows but raw.jsonl is missing or empty"
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
        # Resume from raw.jsonl, which holds the answers. A run killed mid-write can leave a cut-off
        # last line, a raw line with no calls.csv row, or a calls.csv row with no raw line. Keep the
        # first complete raw line per call, drop a cut-off last line, and rewrite both files from it.
        with open(raw_path) as f:
            lines = f.read().split("\n")
        recs = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                assert i >= len(lines) - 2, f"{raw_path} line {i + 1} is not JSON and is not the last line"
                print(f"dropping a cut-off last line of {raw_path}", flush=True)
                continue
            assert set(CALL_FIELDS) <= set(rec), f"{raw_path} line {i + 1} lacks fields"
            recs.append(rec)
        seen, keep = set(), []
        for rec in recs:
            k = (round(float(rec["temperature"]), 3), int(rec["item_id"]), int(rec["draw"]))
            if k not in seen:
                seen.add(k)
                keep.append(rec)
        if len(keep) < len(recs):
            print(f"dropping {len(recs) - len(keep)} duplicate raw line(s)", flush=True)
        with open(raw_path + ".tmp", "w") as f:
            f.writelines(json.dumps(rec) + "\n" for rec in keep)
        with open(calls_path + ".tmp", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CALL_FIELDS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(keep)
        os.replace(raw_path + ".tmp", raw_path)
        os.replace(calls_path + ".tmp", calls_path)
        done = seen
        print(f"resuming: {len(done)} calls already recorded", flush=True)
    todo = [(t, r, d) for t in a.temperatures for r in items.itertuples() for d in range(a.draws)
            if (round(t, 3), r.item_id, d) not in done]
    print(f"{len(todo)} calls to make", flush=True)

    providers = {}
    for t in a.temperatures:
        for arm in items.arm.unique():
            kw = dict(temperature=t, max_tokens=a.max_tokens, cache=None, rate_limit_delay=0)
            if a.provider == "mock":
                kw.update(game=a.game, mode=arm)
            else:
                kw.update(model=a.model)
            providers[(t, arm)] = get_provider(a.provider, **kw)

    lock = threading.Lock()
    new_file = not os.path.exists(calls_path) or os.path.getsize(calls_path) == 0
    fcsv = open(calls_path, "a", newline="")
    w = csv.DictWriter(fcsv, fieldnames=CALL_FIELDS)
    if new_file:
        w.writeheader()
    fraw = open(os.path.join(out, "raw.jsonl"), "a")

    # Fail fast. A permanent error (bad key, no credit, bad request, unknown model) stops the folder
    # at once, and any call that exhausts its retries stops it too. Queued calls are cancelled.
    stop = threading.Event()
    FATAL_STATUS = (400, 401, 402, 403, 404)

    def one(t, r, d):
        if stop.is_set():
            return None
        prov = providers[(t, r.arm)]
        served, ptok, ctok, upstream = a.model, None, None, None
        for attempt in range(8):
            try:
                if a.provider in ("openai", "deepseek", "openrouter"):
                    raw, served, ptok, ctok, upstream = call_with_usage(prov, r.prompt)
                else:
                    raw = prov._call_api(r.prompt)
                break
            except Exception as e:  # rate limits, timeouts
                status = getattr(e, "status_code", None)
                if status in FATAL_STATUS or attempt == 7 or stop.is_set():
                    stop.set()
                    raise
                print(f"[retry] {type(e).__name__}: {str(e)[:150]}", flush=True)
                time.sleep(min(2 ** attempt, 120))
        action, failed = parse(raw, a.game, r.arm, surface_to_canonical)
        row = dict(item_id=r.item_id, game=a.game, arm=r.arm, provider=a.provider, model=a.model,
                   served_model=served, temperature=t, draw=d, action=action, parse_failed=failed,
                   prompt_tokens=ptok, completion_tokens=ctok)
        with lock:
            w.writerow(row)
            fraw.write(json.dumps({**row, "upstream": upstream, "raw": raw}) + "\n")
            fcsv.flush()
            fraw.flush()
        return failed, unreadable(raw, a.game, r.arm, surface_to_canonical)

    # Stop-loss. Calls go out in a seeded random order so the running share of unreadable answers
    # (no action field even on a lenient reading) reflects the whole folder, and the folder stops if
    # that share passes --max-fail-share after --stop-loss-after calls. What was recorded is kept, so
    # the same command resumes.
    np.random.default_rng(SEED).shuffle(todo)
    n = fails = lost = 0
    t0 = time.time()
    ex = ThreadPoolExecutor(max_workers=a.workers)
    try:
        futs = [ex.submit(one, *x) for x in todo]
        for f in as_completed(futs):
            res = f.result()  # re-raises a fatal or exhausted error
            if res is None:
                continue
            fails += res[0]
            lost += res[1]
            n += 1
            if n % 500 == 0:
                print(f"{n}/{len(todo)} calls, {fails} strict parse failures, {lost} unreadable, "
                      f"{time.time() - t0:.0f}s", flush=True)
            if n >= a.stop_loss_after and lost / n > a.max_fail_share:
                stop.set()
                raise SystemExit(f"STOP-LOSS. {lost} of {n} answers unreadable ({lost / n:.1%}), above "
                                 f"{a.max_fail_share:.0%}. Inspect raw.jsonl in {out} before resuming. "
                                 "Unreadable answers already recorded are not asked again, and --max-tokens "
                                 "cannot change in this folder, so a cap problem needs a new --out.")
    except BaseException:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        ex.shutdown(wait=True)
        fcsv.close()
        fraw.close()

    calls = pd.read_csv(calls_path)
    expected = len(a.temperatures) * len(items) * a.draws
    print(f"recorded {len(calls)} of {expected} expected calls; parse failures {calls.parse_failed.mean():.2%}")
    if calls.prompt_tokens.notna().any():
        print(f"tokens: prompt {int(calls.prompt_tokens.sum()):,}, completion {int(calls.completion_tokens.sum()):,}; "
              f"served model(s): {', '.join(sorted(calls.served_model.dropna().astype(str).unique()))}")
    assert len(calls) >= expected, "some calls are missing; rerun the same command to resume"


if __name__ == "__main__":
    main()
