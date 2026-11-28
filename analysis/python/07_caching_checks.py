#!/usr/bin/env python3
"""Checks on cached LLM responses for the Supplementary Materials (no API calls).

The archived runs cached one response per distinct prompt (key: exact prompt, model, temperature;
one cache shared by all runs and seeds). This script quantifies what that means and how much the
results depend on it. Every part writes a CSV to analysis/derived/caching/. Seed 123 throughout.

  1. reuse        share of decisions answered by a reused prompt, per arm, from the raw transcripts
  2. texts        distinct rationale texts behind each coded-reason share (Figs. 4 and 5B)
  3. replay       rebuild each prisoner's-dilemma arm's cached answer table from the agent panels,
                  check that replaying it reproduces every archived run exactly, then flip each answer
  4. perturb      flip each cached GPT answer with probability p (p = 0.05 ... 0.5), 100 runs per p,
                  plus the unperturbed tables on 50 new starting grids
  5. threshold0   classic civil-violence benchmark with activation threshold 0 (the rule the
                  calculator prompt implies) instead of 0.1
  6. resample     summaries of fresh-draw runs from scripts/resample_states.py, if their folders exist:
                  prisoner's dilemma, GPT and DeepSeek's current model (modal vs cached answer,
                  deterministic replay with modal answers, fresh-draw replay sampling each decision
                  from the resampled rates); GPT civil violence (agreement within prompts,
                  activation by net incentive)
  7. tables       LaTeX tables for the SM from the resample CSVs -> analysis/tables/si_caching_resample.tex

Run from the repo root:
  python analysis/python/07_caching_checks.py --raw-root ~/Dropbox/ABM/five_simulation/PD_CV_outputs \
      --resample-root ~/Dropbox/ABM/sm_checks
  python analysis/python/07_caching_checks.py --parts replay perturb threshold0   # no raw transcripts needed
"""
import argparse
import glob
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
from src.agents import llm_pd, llm_cv  # noqa: E402
from src.agents.classic_cv import ClassicCitizenAgent  # noqa: E402
from src.models.civil_violence import CivilViolenceModel  # noqa: E402
from src.models.pd_grid import PDGridModel  # noqa: E402

SEED = 123
RUNS = os.path.join(ROOT, "data/runs/five_simulation/PD_CV_outputs")
RUN_INDEX = os.path.join(ROOT, "analysis/derived/run_index.csv")
TEXT = next(p for p in [os.path.join(ROOT, "analysis/derived/text"), os.path.join(ROOT, "data/derived_text")]
            if os.path.exists(os.path.join(p, "deviation_labels.csv.gz")))
OUT = os.path.join(ROOT, "analysis/derived/caching")
COOP, DEF = "COOPERATE", "DEFECT"
ARMS = ["calculator", "reasoner", "roleplayer"]
ri = pd.read_csv(RUN_INDEX)


def five_seed(game, arm, provider):
    r = ri[(ri.game == game) & (ri.agent_type == arm) & (ri.provider == provider)
           & (ri.batch == "five_seed") & (~ri.excluded_duplicate.astype(bool))]
    assert len(r) == 5, f"{game}/{arm}/{provider}: {len(r)} runs"
    return r.sort_values("seed")[["run_id", "seed"]].itertuples(index=False)


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"wrote analysis/derived/caching/{name}")
    print(df.to_string(index=False, max_rows=60), "\n", flush=True)


# ---------------------------------------------------------------- 1. reuse
def part_reuse(raw_root):
    rows = []
    for game in ["pd", "cv"]:
        for provider in ["openai", "deepseek"]:
            for arm in ARMS:
                seen, n_all, n_tail, reused_all, reused_tail = set(), 0, 0, 0, 0
                for rid, seed in five_seed(game, arm, provider):
                    path = os.path.join(os.path.expanduser(raw_root), rid, "llm_interactions.jsonl")
                    assert os.path.exists(path), f"missing {path}"
                    with open(path) as f:
                        for line in f:
                            d = json.loads(line)
                            p = d["prompt"]
                            hit = p in seen  # the shared cache answered this decision
                            seen.add(p)
                            n_all += 1
                            reused_all += hit
                            if d["step"] >= 51:
                                n_tail += 1
                                reused_tail += hit
                rows.append(dict(game=game, provider=provider, arm=arm, decisions=n_all,
                                 distinct_prompts=len(seen), reused_share_all=reused_all / n_all,
                                 decisions_steps51_100=n_tail, reused_share_steps51_100=reused_tail / n_tail))
    # runs are processed in seed order, so "reused" counts prompts first seen in an earlier decision
    # or an earlier seed of the same arm, which is what the shared cache returned
    save(pd.DataFrame(rows).round(4), "reuse_by_arm.csv")


# ---------------------------------------------------------------- 2. texts
def part_texts():
    d = pd.read_csv(os.path.join(TEXT, "deviation_labels.csv.gz"), low_memory=False)
    a = (d.groupby(["game", "mode", "model", "label"])
          .agg(decisions=("text", "size"), distinct_texts=("text", "nunique")).reset_index())
    out = [a]
    ic_path = os.path.join(TEXT, "ic_signal_labels.csv.gz")
    if os.path.exists(ic_path):
        ic = pd.read_csv(ic_path, low_memory=False)
        ic = ic[(ic.step >= 51) & ic.label.notna()]
        b = ic.groupby(["mode", "label"]).agg(decisions=("text", "size"), distinct_texts=("text", "nunique")).reset_index()
        b.insert(0, "game", "ic")
        b.insert(2, "model", "gpt")
        out.append(b)
    save(pd.concat(out, ignore_index=True), "distinct_rationale_texts.csv")


# ---------------------------------------------------------------- 3-4. replay, flips, perturbation
class _Stats:
    unseen = 0
    total = 0


def pd_table(arm, provider):
    tab, runs = {}, []
    for rid, seed in five_seed("pd", arm, provider):
        p = pd.read_parquet(os.path.join(RUNS, rid, "agent_panel.parquet"))
        ts = pd.read_csv(os.path.join(RUNS, rid, "time_series.csv"))
        runs.append((seed, ts.cooperation_rate.values[:100]))
        p = p[~p.parse_failed.astype(bool)]
        for k, acts in p.groupby(["action_before", "coop_count", "best_neighbor_action"]).action.agg(set).items():
            assert len(acts) == 1, f"{arm}/{provider} {k}: two archived answers"
            a = acts.pop()
            assert tab.get(k, a) == a
            tab[k] = a
    return tab, runs


def replay(table, seed, mode, steps=100):
    def decide(self):
        obs = self.get_local_observation()
        k = (self.action, obs["coop_count"], obs["strategy_of_neighbor_with_highest_payoff"])
        _Stats.total += 1
        if k in table:
            self.next_action = table[k]
        else:  # unseen situation: keep the previous action, as the simulation does on a parse failure
            _Stats.unseen += 1
            self.next_action = self.action
    llm_pd.LLMPDAgent.decide = decide
    m = PDGridModel(width=20, height=20, agent_type="llm", mode=mode, llm_provider=object(),
                    initial_cooperation_prob=0.5, seed=seed)
    coop = []
    for _ in range(steps):
        m.step()
        coop.append(np.mean([a.action == COOP for a in m.agents if hasattr(a, "action")]))
    return np.array(coop)


def replay_stochastic(prob, seed, mode, rng, steps=100):
    """Each decision is a fresh draw: cooperate with the situation's resampled probability."""
    def decide(self):
        obs = self.get_local_observation()
        k = (self.action, obs["coop_count"], obs["strategy_of_neighbor_with_highest_payoff"])
        _Stats.total += 1
        if k in prob:
            self.next_action = COOP if rng.random() < prob[k] else DEF
        else:
            _Stats.unseen += 1
            self.next_action = self.action
    llm_pd.LLMPDAgent.decide = decide
    m = PDGridModel(width=20, height=20, agent_type="llm", mode=mode, llm_provider=object(),
                    initial_cooperation_prob=0.5, seed=seed)
    coop = []
    for _ in range(steps):
        m.step()
        coop.append(np.mean([a.action == COOP for a in m.agents if hasattr(a, "action")]))
    return np.array(coop)


def flip(a):
    return DEF if a == COOP else COOP


def part_replay():
    rows, checks = [], []
    for provider in ["openai", "deepseek"]:
        for arm in ARMS:
            tab, runs = pd_table(arm, provider)
            _Stats.unseen = _Stats.total = 0
            tails = []
            for seed, archived in runs:
                c = replay(tab, seed, arm)
                assert np.allclose(c, archived), f"replay of {arm}/{provider} seed {seed} does not match"
                tails.append(c[50:].mean())
            checks.append(dict(provider=provider, arm=arm, table_entries=len(tab), replay_exact=True,
                               tail_cooperation=np.mean(tails)))
            for k, a in tab.items():
                t2 = dict(tab)
                t2[k] = flip(a)
                _Stats.unseen = _Stats.total = 0
                fl = [replay(t2, s, arm)[50:].mean() for s, _ in runs]
                rows.append(dict(provider=provider, arm=arm, own=k[0], coop_neighbors=k[1], best=k[2],
                                 cached=a, base_cooperation=np.mean(tails), flipped_cooperation=np.mean(fl),
                                 min_seed=min(fl), max_seed=max(fl), unseen_share=_Stats.unseen / _Stats.total))
    save(pd.DataFrame(checks).round(4), "replay_check.csv")
    save(pd.DataFrame(rows).round(4), "single_flips.csv")


def part_perturb():
    rng = np.random.default_rng(SEED)
    rows = []
    for arm in ["calculator", "roleplayer"]:
        tab, runs = pd_table(arm, "openai")
        seeds = [s for s, _ in runs]
        keys = list(tab)
        for s in range(123, 173):
            _Stats.unseen = _Stats.total = 0
            rows.append(dict(arm=arm, analysis="new_grid", p=0.0, grid_seed=s,
                             tail_cooperation=replay(tab, s, arm)[50:].mean(), unseen_share=_Stats.unseen / _Stats.total))
        for p in [0.05, 0.10, 0.20, 0.30, 0.50]:
            for r in range(100):
                fl = rng.random(len(keys)) < p
                t2 = {k: (flip(v) if f else v) for (k, v), f in zip(tab.items(), fl)}
                s = seeds[r % len(seeds)]
                _Stats.unseen = _Stats.total = 0
                rows.append(dict(arm=arm, analysis="perturb", p=p, grid_seed=s,
                                 tail_cooperation=replay(t2, s, arm)[50:].mean(), unseen_share=_Stats.unseen / _Stats.total))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "perturbation_runs.csv"), index=False)
    summ = (df.groupby(["arm", "analysis", "p"]).tail_cooperation
              .agg(n="size", mean="mean", p10=lambda x: x.quantile(.1), median="median",
                   p90=lambda x: x.quantile(.9), share_zero=lambda x: (x < 0.01).mean()).reset_index())
    save(summ.round(3), "perturbation_summary.csv")


# ---------------------------------------------------------------- 5. threshold 0
def run_cv_classic(seed, threshold, steps=100):
    m = CivilViolenceModel(width=40, height=40, citizen_density=0.7, cop_density=0.04, citizen_vision=7,
                           cop_vision=7, legitimacy=0.82, max_jail_term=30, movement=True,
                           agent_type="classic", seed=seed)
    cits = [a for a in m.agents if isinstance(a, ClassicCitizenAgent)]
    assert cits and all(abs(a.threshold - 0.1) < 1e-12 for a in cits)
    for a in cits:
        a.threshold = threshold
    for _ in range(steps):
        m.step()
    return m.datacollector.get_model_vars_dataframe().reset_index(drop=True)


def part_threshold0():
    rows = []
    for rid, seed in five_seed("cv", "classic", "mock"):
        archived = pd.read_csv(os.path.join(RUNS, rid, "time_series.csv"))
        base = run_cv_classic(seed, 0.1)
        assert np.allclose(base.quiet_rate.values, archived.quiet_rate.values[:100]), f"seed {seed} replay"
        t0 = run_cv_classic(seed, 0.0)
        rows.append(dict(seed=seed, replay_exact=True, mobilized_threshold_0_1=1 - base.quiet_rate[50:].mean(),
                         mobilized_threshold_0=1 - t0.quiet_rate[50:].mean(), jailed_threshold_0=t0.jailed_rate[50:].mean()))
    df = pd.DataFrame(rows)
    df = pd.concat([df, pd.DataFrame([dict(seed="mean", replay_exact=True,
                                           **df.drop(columns=["seed", "replay_exact"]).mean().to_dict())])])
    save(df.round(4), "classic_cv_threshold0.csv")


# ---------------------------------------------------------------- 6. resample summaries
def lenient(raw, game, arm):
    """Read the action field even when the JSON is malformed (e.g. a trailing comma)."""
    mod = llm_pd if game == "pd" else llm_cv
    m = re.search(r'"action"\s*:\s*"([^"]+)"', raw or "")
    if not m or m.group(1) not in mod._SURFACE_LABELS[arm]:
        return ""
    return mod._SURFACE_TO_CANONICAL[arm][m.group(1)]


def load_resample(folder, game):
    items = pd.read_csv(os.path.join(folder, "items.csv"))
    raw = pd.read_json(os.path.join(folder, "raw.jsonl"), lines=True)
    raw["action_lenient"] = [lenient(r, game, a) for r, a in zip(raw.raw, raw.arm)]
    raw["action_strict"] = raw.action.fillna("")
    return items, raw


def pd_resample_summary(folder, provider, label):
    """Per-situation summary of fresh prisoner's-dilemma draws, then replays of the grid with
    (a) the cached answers, (b) the modal fresh answer, (c) a fresh draw for every decision."""
    items, raw = load_resample(folder, "pd")
    g = raw.groupby("item_id").agg(draws=("draw", "size"), strict_failures=("parse_failed", "sum"),
                                   coop_share_lenient=("action_lenient", lambda x: (x == COOP).sum() / max((x != "").sum(), 1)),
                                   unreadable=("action_lenient", lambda x: (x == "").mean())).reset_index()
    assert (g.unreadable < 1).all(), f"{label}: a situation has no readable draw"
    g["modal_answer"] = np.where(g.coop_share_lenient > 0.5, COOP, DEF)  # share among readable draws
    s = items.drop(columns="prompt", errors="ignore").merge(g, on="item_id", validate="one_to_one")
    assert len(s) == len(items), f"{label}: {len(items) - len(s)} situations have no draws"
    s["modal_equals_cached"] = s.modal_answer == s.cached_action
    s["served_models"] = ", ".join(sorted(raw.served_model.astype(str).unique()))
    save(s.round(3), f"resample_{label}_pd_by_situation.csv")
    rows = []
    for arm in ARMS:
        tab, runs = pd_table(arm, provider)
        sub = s[s.arm == arm]
        modal = {(r.own, r.coop_count, r.best): r.modal_answer for r in sub.itertuples()}
        assert set(modal) == set(tab), f"{label}/{arm}: resampled situations differ from the cached table"
        _Stats.unseen = _Stats.total = 0
        tails = [replay(modal, seed, arm)[50:].mean() for seed, _ in runs]
        prob = {(r.own, r.coop_count, r.best): r.coop_share_lenient for r in sub.itertuples()}
        rng = np.random.default_rng(SEED)
        fresh = [replay_stochastic(prob, seed, arm, rng)[50:].mean() for seed, _ in runs for _rep in range(4)]
        rows.append(dict(provider=provider, arm=arm, situations=len(modal),
                         modal_differs_from_cached=int((~sub.modal_equals_cached).sum()),
                         cached_cooperation=np.mean([replay(tab, s_, arm)[50:].mean() for s_, _ in runs]),
                         modal_cooperation=np.mean(tails), modal_min_seed=min(tails), modal_max_seed=max(tails),
                         fresh_draw_cooperation=np.mean(fresh), fresh_min=min(fresh), fresh_max=max(fresh),
                         unseen_share=_Stats.unseen / _Stats.total, draws_per_situation=int(s.draws.min()),
                         unreadable_share=(sub.unreadable * sub.draws).sum() / sub.draws.sum(),
                         served_models=s.served_models.iloc[0]))
    save(pd.DataFrame(rows).round(4), f"resample_{label}_pd_replay.csv")


def part_resample(root):
    root = os.path.expanduser(root)
    for sub, provider, label in [("gpt_pd", "openai", "gpt"), ("deepseek_drift_pd", "deepseek", "deepseek")]:
        if os.path.exists(os.path.join(root, sub, "raw.jsonl")):
            pd_resample_summary(os.path.join(root, sub), provider, label)
    cv = os.path.join(root, "gpt_cv")
    if os.path.exists(os.path.join(cv, "raw.jsonl")):
        items, raw = load_resample(cv, "cv")
        g = raw.groupby("item_id").agg(draws=("draw", "size"),
                                       active_share=("action_lenient", lambda x: (x == "ACTIVE").mean()),
                                       unreadable=("action_lenient", lambda x: (x == "").mean())).reset_index()
        g["unanimous"] = (g.active_share == 0) | (g.active_share == 1)
        s = items.drop(columns="prompt", errors="ignore").merge(g, on="item_id")
        save(s.round(3), "resample_gpt_cv_by_prompt.csv")
        b = (s.groupby("bin").agg(prompts=("item_id", "size"), cached_active=("cached_action", lambda x: (x == "ACTIVE").mean()),
                                  resampled_active=("active_share", "mean"), share_unanimous=("unanimous", "mean"))
               .reset_index())
        save(b.round(3), "resample_gpt_cv_by_bin.csv")



# ---------------------------------------------------------------- 7. tables
def part_tables():
    """SM tables from the resample CSVs written by part 6."""
    path = os.path.join(OUT, "resample_gpt_pd_replay.csv")
    assert os.path.exists(path), "run the resample part first"
    rep = [pd.read_csv(path)]
    ds_path = os.path.join(OUT, "resample_deepseek_pd_replay.csv")
    if os.path.exists(ds_path):
        rep.append(pd.read_csv(ds_path))
    rep = pd.concat(rep)
    model = {"openai": "GPT", "deepseek": "DeepSeek"}
    framing = {"calculator": "Calculator", "reasoner": "Reasoner", "roleplayer": "Role-player"}
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{\textbf{Prisoner's dilemma with fresh draws instead of cached answers.} "
             r"The archived runs cached one response per distinct prompt, so every agent in the same situation "
             r"(own last action, number of cooperating neighbors, best neighbor's action, own payoff) received the "
             r"same answer. We re-queried every situation without the cache and replayed each arm's five seeds on the "
             r"archived grid code. Cooperation is the mean share of cooperators in steps 51--100. \emph{Cached} "
             r"replays the archived answers and reproduces the archived runs exactly. \emph{Modal} uses each "
             r"situation's most common fresh answer. \emph{Fresh draws} draws every decision from the situation's "
             r"fresh cooperation rate (four runs per seed, range across the 20 runs in brackets). "
             + " ".join(f"{model[p]} draws came from {g.served_models.iloc[0]}"
                        + (" (the model DeepSeek now serves under the archived model name deepseek-v4-flash)"
                           if p == "deepseek" else "")
                        + f", {int(g.draws_per_situation.iloc[0])} per "
                        + ("situation, at temperature 0 as in the archived runs" if p == "deepseek"
                           else "situation, at the default temperature as in the archived runs")
                        + (f"; {(g.unreadable_share * g.situations).sum() / g.situations.sum():.1%} of draws gave no "
                           "readable answer and are excluded.".replace("%", r"\%") if (g.unreadable_share > 0).any() else ".")
                        for p, g in rep.groupby("provider", sort=False))
             + r" Values are in \texttt{analysis/derived/caching/resample\_*\_pd\_replay.csv}.}",
             r"\label{tab:resample-pd}", r"\small",
             r"\begin{tabular}{llrrrrl}", r"\hline",
             r" & & & Modal answer & \multicolumn{3}{c}{Cooperation, steps 51--100} \\",
             r"Model & Framing & Situations & differs from cached & Cached & Modal & Fresh draws \\", r"\hline"]
    for r in rep.itertuples():
        lines.append(f"{model[r.provider]} & {framing[r.arm]} & {r.situations} & {r.modal_differs_from_cached} & "
                     f"{r.cached_cooperation:.3f} & {r.modal_cooperation:.3f} & "
                     f"{r.fresh_draw_cooperation:.3f} [{r.fresh_min:.3f}, {r.fresh_max:.3f}] \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    cv_path = os.path.join(OUT, "resample_gpt_cv_by_bin.csv")
    assert os.path.exists(cv_path), "run the resample part first"
    b = pd.read_csv(cv_path)
    byp = pd.read_csv(os.path.join(OUT, "resample_gpt_cv_by_prompt.csv"))
    assert int(b.prompts.sum()) == len(byp), "bin and prompt files disagree"
    lines += [r"\begin{table}[H]", r"\centering",
              r"\caption{\textbf{Civil violence calculator agents (GPT) with fresh draws.} "
              f"We drew {int(b.prompts.iloc[0])} archived prompts at random (seed {SEED}) from each 0.05 interval of "
              r"net incentive (grievance minus risk aversion times arrest probability) among steps 51--100 of the "
              f"five calculator runs, and queried each prompt {int(byp.draws.iloc[0])} times without the cache "
              f"({rep[rep.provider == 'openai'].served_models.iloc[0]}, default temperature). "
              r"\emph{Cached} is the share of sampled prompts whose archived answer was active. \emph{Fresh} is the "
              r"share of fresh draws that were active. \emph{Unanimous} is the share of prompts whose fresh draws all "
              f"gave the same answer. Overall, {byp.cached_action.eq('ACTIVE').mean():.3f} of cached and "
              f"{byp.active_share.mean():.3f} of fresh answers were active. "
              r"Values are in \texttt{analysis/derived/caching/resample\_gpt\_cv\_by\_bin.csv}.}",
              r"\label{tab:resample-cv}", r"\small",
              r"\begin{tabular}{lrrrr}", r"\hline",
              r"Net incentive & Prompts & Cached active & Fresh active & Unanimous \\", r"\hline"]
    for r in b.itertuples():
        lo, hi = round(r.bin, 2) + 0.0, round(r.bin + 0.05, 2) + 0.0  # + 0.0 turns -0.0 into 0.0
        lines.append(f"$[{lo:.2f}, {hi:.2f})$ & {r.prompts} & {r.cached_active:.2f} & {r.resampled_active:.2f} & "
                     f"{r.share_unanimous:.2f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    tdir = os.path.join(ROOT, "analysis/tables")
    os.makedirs(tdir, exist_ok=True)
    with open(os.path.join(tdir, "si_caching_resample.tex"), "w") as f:
        f.write("\n".join(lines))
    print("wrote analysis/tables/si_caching_resample.tex")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+",
                    default=["reuse", "texts", "replay", "perturb", "threshold0", "resample", "tables"])
    ap.add_argument("--raw-root", default="~/Dropbox/ABM/five_simulation/PD_CV_outputs")
    ap.add_argument("--resample-root", default="~/Dropbox/ABM/sm_checks")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for part in a.parts:
        print(f"== {part}", flush=True)
        {"reuse": lambda: part_reuse(a.raw_root), "texts": part_texts, "replay": part_replay,
         "perturb": part_perturb, "threshold0": part_threshold0,
         "resample": lambda: part_resample(a.resample_root), "tables": part_tables}[part]()


if __name__ == "__main__":
    main()
