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

Outputs in --out (appended, so a rerun resumes): items.csv (situations and archived answers),
calls.csv (one row per call), raw.jsonl (calls plus prompt and raw response).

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
  # any of the above with --provider mock runs without a key or cost
"""
import argparse
import csv
import json
import os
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

SEED = 123
CALL_FIELDS = ["item_id", "game", "arm", "provider", "model", "served_model", "temperature", "draw",
               "action", "parse_failed", "prompt_tokens", "completion_tokens"]


def five_seed_runs(run_index, game, arm, provider):
    ri = pd.read_csv(run_index)
    keep = ri[(ri.game == game) & (ri.agent_type == arm) & (ri.provider == provider)
              & (ri.batch == "five_seed") & (~ri.excluded_duplicate.astype(bool))].run_id.tolist()
    assert len(keep) == 5, f"expected 5 five-seed runs for {game}/{arm}/{provider}, got {len(keep)}"
    return keep


def pd_items(a, provider):
    rows = []
    for arm in a.arms:
        frames = []
        for rid in five_seed_runs(a.run_index, "pd", arm, provider):
            path = os.path.join(a.runs_root, rid, "agent_panel.parquet")
            assert os.path.exists(path), f"missing {path}"
            frames.append(pd.read_parquet(path))
        p = pd.concat(frames)
        p = p[~p.parse_failed.astype(bool)]
        g = p.groupby(["action_before", "coop_count", "best_neighbor_action", "payoff"]).action
        st = g.agg(cached_action="first", n_cached_decisions="size", n_answers="nunique").reset_index()
        assert (st.n_answers == 1).all(), "a situation received two different archived answers"
        implied = np.where(st.action_before == "COOPERATE", 3.0 * st.coop_count,
                           5.0 * st.coop_count + (8 - st.coop_count))
        assert np.allclose(implied, st.payoff), "payoff does not match own action and neighbours"
        for r in st.itertuples():
            obs = {"my_action": r.action_before, "my_payoff": float(r.payoff), "num_neighbors": 8,
                   "coop_count": int(r.coop_count), "defect_count": 8 - int(r.coop_count),
                   "coop_rate": int(r.coop_count) / 8,
                   "strategy_of_neighbor_with_highest_payoff": r.best_neighbor_action, "x": 0, "y": 0}
            prompt = llm_pd.LLMPDAgent._build_prompt(SimpleNamespace(mode=arm, action=r.action_before), obs)
            rows.append(dict(arm=arm, own=r.action_before, coop_count=int(r.coop_count),
                             best=r.best_neighbor_action, payoff=float(r.payoff),
                             cached_action=r.cached_action, n_cached_decisions=int(r.n_cached_decisions),
                             prompt=prompt))
    return pd.DataFrame(rows)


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
            u.prompt_tokens if u else None, u.completion_tokens if u else None)


def parse(raw, game, arm):
    mod = llm_pd if game == "pd" else llm_cv
    try:
        d = parse_llm_response(raw, mod._SURFACE_LABELS[arm])
        return mod._SURFACE_TO_CANONICAL[arm][d.action], False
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
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)  # same as the archived runs
    ap.add_argument("--runs-root", default="data/runs/five_simulation/PD_CV_outputs")
    ap.add_argument("--raw-root", default="~/Dropbox/ABM/five_simulation/PD_CV_outputs")
    ap.add_argument("--run-index", default="analysis/derived/run_index.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(ROOT)

    panel_provider = a.panel_provider or ("openai" if a.provider == "mock" else a.provider)
    key = {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}.get(a.provider)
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
    print(f"{len(items)} situations ({a.game}, archived runs from {panel_provider}): "
          + ", ".join(f"{k} {v}" for k, v in items.arm.value_counts().items()), flush=True)

    calls_path = os.path.join(out, "calls.csv")
    done = set()
    if os.path.exists(calls_path) and os.path.getsize(calls_path) > 0:
        prev = pd.read_csv(calls_path)
        assert list(prev.columns) == CALL_FIELDS, "calls.csv has different columns; use a new --out"
        done = set(zip(prev.temperature.round(3), prev.item_id, prev.draw))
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

    def one(t, r, d):
        prov = providers[(t, r.arm)]
        served, ptok, ctok = a.model, None, None
        for attempt in range(8):
            try:
                if a.provider in ("openai", "deepseek"):
                    raw, served, ptok, ctok = call_with_usage(prov, r.prompt)
                else:
                    raw = prov._call_api(r.prompt)
                break
            except Exception as e:  # rate limits, timeouts
                if attempt == 7:
                    raise
                print(f"[retry] {type(e).__name__}: {str(e)[:150]}", flush=True)
                time.sleep(min(2 ** attempt, 120))
        action, failed = parse(raw, a.game, r.arm)
        row = dict(item_id=r.item_id, game=a.game, arm=r.arm, provider=a.provider, model=a.model,
                   served_model=served, temperature=t, draw=d, action=action, parse_failed=failed,
                   prompt_tokens=ptok, completion_tokens=ctok)
        with lock:
            w.writerow(row)
            fraw.write(json.dumps({**row, "raw": raw}) + "\n")
            fcsv.flush()
            fraw.flush()
        return failed

    n = fails = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, *x) for x in todo]
        for f in as_completed(futs):
            fails += f.result()
            n += 1
            if n % 500 == 0:
                print(f"{n}/{len(todo)} calls, {fails} parse failures, {time.time() - t0:.0f}s", flush=True)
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
