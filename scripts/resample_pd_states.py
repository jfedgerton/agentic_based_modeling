#!/usr/bin/env python3
"""Resample LLM answers for every prisoner's-dilemma situation seen in the archived runs.

The archived runs cached one response per distinct prompt and reused it for every agent,
step and seed. This script asks the model again, N times per situation, with no cache,
at each requested temperature. It reuses the agents' own prompt builder and parser, so
each prompt is identical to the one the archived runs sent.

A "situation" is (own action, number of cooperating neighbours, best neighbour's action,
own payoff), read from the archived agent panels. Payoff is fixed by the first two, so it
is carried along for the prompt only.

Output (one row per call, appended so an interrupted run resumes where it stopped):
  <out>/pd_resample_calls.csv      arm, provider, model, temperature, state_id, draw,
                                   own, coop_count, best, payoff, action, parse_failed
  <out>/pd_resample_raw.jsonl      the same rows plus prompt and raw response
  <out>/pd_resample_states.csv     the situation list with its archived (cached) answer

Example (DeepSeek, six temperatures, 100 draws each, 16 parallel calls):
  export DEEPSEEK_API_KEY=...
  python scripts/resample_pd_states.py --provider deepseek --model deepseek-v4-flash \
      --temperatures 0 0.2 0.4 0.6 0.8 1.0 --draws 100 --workers 16 \
      --runs-root data/runs/five_simulation/PD_CV_outputs --out outputs/pd_resample

Dry run without an API key:
  python scripts/resample_pd_states.py --provider mock --draws 2 --temperatures 0 --out /tmp/pd_mock
"""
import argparse
import csv
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agents.base import parse_llm_response  # noqa: E402
from src.agents import llm_pd  # noqa: E402
from src.llm.provider import get_provider  # noqa: E402

ARMS = ("calculator", "reasoner", "roleplayer")
FIELDS = ["arm", "provider", "model", "served_model", "temperature", "state_id", "draw", "own",
          "coop_count", "best", "payoff", "action", "parse_failed", "prompt_tokens", "completion_tokens"]


def load_states(runs_root, arm, provider_name, run_index):
    """Distinct situations (and their single archived answer) for one arm and provider."""
    ri = pd.read_csv(run_index)
    keep = ri[(ri.game == "pd") & (ri.agent_type == arm) & (ri.provider == provider_name)
              & (ri.batch == "five_seed") & (~ri.excluded_duplicate.astype(bool))].run_id
    assert len(keep) == 5, f"expected 5 five-seed runs for {arm}/{provider_name}, got {len(keep)}"
    frames = []
    for rid in keep:
        path = os.path.join(runs_root, rid, "agent_panel.parquet")
        assert os.path.exists(path), f"missing {path}"
        frames.append(pd.read_parquet(path))
    p = pd.concat(frames)
    p = p[~p.parse_failed.astype(bool)]
    g = p.groupby(["action_before", "coop_count", "best_neighbor_action", "payoff"]).action
    st = g.agg(cached_action="first", n_cached_decisions="size", n_answers="nunique").reset_index()
    assert (st.n_answers == 1).all(), "a situation received two different archived answers"
    # payoff must be a function of own action and cooperating neighbours (8 neighbours, T5 R3 P1 S0)
    implied = st.apply(lambda r: 3.0 * r.coop_count if r.action_before == "COOPERATE"
                       else 5.0 * r.coop_count + (8 - r.coop_count), axis=1)
    assert (abs(implied - st.payoff) < 1e-9).all(), "payoff does not match own action and neighbours"
    st = st.rename(columns={"action_before": "own", "best_neighbor_action": "best"})
    st.insert(0, "arm", arm)
    return st.drop(columns="n_answers")


def build_prompt(arm, own, coop_count, best, payoff):
    obs = {"my_action": own, "my_payoff": float(payoff), "num_neighbors": 8,
           "coop_count": int(coop_count), "defect_count": 8 - int(coop_count),
           "coop_rate": int(coop_count) / 8, "strategy_of_neighbor_with_highest_payoff": best,
           "x": 0, "y": 0}
    return llm_pd.LLMPDAgent._build_prompt(SimpleNamespace(mode=arm, action=own), obs)


def call_with_usage(prov, prompt):
    """Same request the simulation sends (see src/llm/provider.py), but also returns the model id
    the API reports and the token counts, so the output documents the exact snapshot and cost."""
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


def parse(raw, arm):
    try:
        d = parse_llm_response(raw, llm_pd._SURFACE_LABELS[arm])
        return llm_pd._SURFACE_TO_CANONICAL[arm][d.action], False
    except Exception:  # same treatment as a parse failure in the simulation
        return "", True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--panel-provider", default=None,
                    help="provider whose archived panels define the situations (default: --provider)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)  # same as the archived runs
    ap.add_argument("--runs-root", default="data/runs/five_simulation/PD_CV_outputs")
    ap.add_argument("--run-index", default="analysis/derived/run_index.csv")
    ap.add_argument("--out", default="outputs/pd_resample")
    a = ap.parse_args()

    panel_provider = a.panel_provider or ("deepseek" if a.provider == "mock" else a.provider)
    if a.provider == "deepseek":
        assert os.environ.get("DEEPSEEK_API_KEY"), "set DEEPSEEK_API_KEY first"
    if a.provider == "openai":
        assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"
    os.makedirs(a.out, exist_ok=True)

    states = pd.concat([load_states(a.runs_root, arm, panel_provider, a.run_index) for arm in a.arms],
                       ignore_index=True)
    states.insert(1, "state_id", range(len(states)))
    states.insert(1, "panel_provider", panel_provider)
    states.to_csv(os.path.join(a.out, "pd_resample_states.csv"), index=False)
    print(f"{len(states)} situations: " + ", ".join(f"{k} {v}" for k, v in states.arm.value_counts().items()))

    calls_path = os.path.join(a.out, "pd_resample_calls.csv")
    done = set()
    if os.path.exists(calls_path):
        prev = pd.read_csv(calls_path)
        assert list(prev.columns) == FIELDS, f"{calls_path} has different columns; use a new --out folder"
        done = set(zip(prev.temperature.round(3), prev.state_id, prev.draw))
        print(f"resuming: {len(done)} calls already recorded")
    todo = [(t, r, d) for t in a.temperatures for r in states.itertuples() for d in range(a.draws)
            if (round(t, 3), r.state_id, d) not in done]
    print(f"{len(todo)} calls to make")

    providers = {}
    for t in a.temperatures:
        kw = dict(model=a.model, temperature=t, max_tokens=a.max_tokens, cache=None, rate_limit_delay=0)
        if a.provider == "mock":
            kw.pop("model")
        providers[t] = {arm: get_provider(a.provider, **kw, **({"game": "pd", "mode": arm}
                                                               if a.provider == "mock" else {}))
                        for arm in a.arms}

    lock = threading.Lock()
    new_file = not os.path.exists(calls_path)
    fcsv = open(calls_path, "a", newline="")
    w = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    fraw = open(os.path.join(a.out, "pd_resample_raw.jsonl"), "a")

    def one(t, r, d):
        prompt = build_prompt(r.arm, r.own, r.coop_count, r.best, r.payoff)
        prov = providers[t][r.arm]
        served, ptok, ctok = a.model, None, None
        for attempt in range(8):
            try:
                if a.provider in ("openai", "deepseek"):
                    raw, served, ptok, ctok = call_with_usage(prov, prompt)  # no cache
                else:
                    raw = prov._call_api(prompt)  # mock
                break
            except Exception as e:  # rate limits, timeouts
                if attempt == 7:
                    raise
                print(f"[retry] {type(e).__name__}: {str(e)[:150]}", flush=True)
                time.sleep(min(2 ** attempt, 120))
        action, failed = parse(raw, r.arm)
        row = dict(arm=r.arm, provider=a.provider, model=a.model, served_model=served, temperature=t,
                   state_id=r.state_id, draw=d, own=r.own, coop_count=r.coop_count, best=r.best,
                   payoff=r.payoff, action=action, parse_failed=failed,
                   prompt_tokens=ptok, completion_tokens=ctok)
        with lock:
            w.writerow(row)
            fraw.write(json.dumps({**row, "prompt": prompt, "raw": raw}) + "\n")
        return failed

    n = fails = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, *x) for x in todo]
        for f in as_completed(futs):
            fails += f.result()
            n += 1
            if n % 500 == 0:
                with lock:
                    fcsv.flush(); fraw.flush()
                print(f"{n}/{len(todo)} calls, {fails} parse failures, {time.time() - t0:.0f}s", flush=True)
    # final token totals (for the cost check)
    fcsv.close(); fraw.close()

    calls = pd.read_csv(calls_path)
    expected = len(a.temperatures) * len(states) * a.draws
    print(f"recorded {len(calls)} of {expected} expected calls; parse failures {calls.parse_failed.mean():.2%}")
    if calls.prompt_tokens.notna().any():
        print(f"tokens: prompt {int(calls.prompt_tokens.sum()):,}, completion {int(calls.completion_tokens.sum()):,}; "
              f"served model(s): {', '.join(sorted(calls.served_model.dropna().unique()))}")
    assert len(calls) >= expected, "some calls are missing; rerun the same command to resume"


if __name__ == "__main__":
    main()
