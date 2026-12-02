#!/usr/bin/env python3
"""SPD robustness checks for the Supplementary Materials (no API calls).

Reads the fresh-draw folders written by scripts/resample_states.py (schema at the top of that file)
and writes CSVs to analysis/derived/robustness/ and analysis/tables/si_spd_robustness.tex.
If --root holds mock draws (DRY=1), every output goes to <root>/analysis_mock/ instead.
Seed 123 for all randomness. Simulation seeds are 42-46, as in the archived runs.

  1. probs        fresh-draw choice probabilities for Fig. 3A, from the archived-state resamples under
                  --resample-root (gpt_pd, deepseek_drift_pd). Per situation, the cooperation rate
                  among readable draws. Per (own last action, best neighbor's action) cell, that rate
                  weighted by n_cached_decisions (archived decisions in the situation, steps 1-100.
                  A per-step count is not stored). Next to it the cached value Fig. 3A shows, from
                  the agent panels, steps 51-100 (same definition as analysis/R/07_decision_rules.R).
  2. perm         GPT vs DeepSeek tail cooperation in fresh-draw replays of the archived-state
                  resamples (5 seeds x 4 runs per framing, same logic and random stream as
                  07_caching_checks.py), two-sample permutation test on the difference in means,
                  10,000 permutations.
  3. conditions   every folder under --root with a run_info.json. Per situation the readable
                  cooperation rate and unreadable share. Per framing a modal replay (5 seeds) and a
                  fresh-draw replay (5 seeds x 4 runs) under the folder's payoff matrix,
                  self-interaction rule and initial cooperation probability. Tail = steps 51-100.
                  Also the classic imitate-best rule under the baseline and Nowak-May settings.
                  A framing with a situation that has no readable draw is left out with a WARNING and
                  listed in conditions_no_readable.csv, the rest is written, and the script exits 1.
  4. rationales   which action a rationale endorses (regex, endorsed_action below), validated against
                  the 30 hand-coded archived texts in pd_rationale_codes.csv, then the share of
                  readable draws whose rationale endorses the action not taken, for the baseline
                  and rationale_first folders under --root.
  5. agreement    hand codes (validation/hand_codes.csv) against the rule labels in the validation keys.
                  Per task, unweighted raw agreement and Cohen's kappa, next to the figures the
                  manuscript reports. The code-to-label mapping is documented above part_agreement.
  6. tables       analysis/tables/si_spd_robustness.tex, tables (a) to (d), and analysis/tables/si_spd_situations.tex
                  (all 32 situations, cached and fresh answers, baseline prompts). A table whose input CSV
                  is absent is skipped with a printed note.

Run from the repo root:
  python analysis/python/08_spd_robustness.py --root ~/Dropbox/ABM/spd_robustness \
      --resample-root ~/Dropbox/ABM/sm_checks
  python analysis/python/08_spd_robustness.py --parts probs perm tables --resample-root ~/Dropbox/ABM/sm_checks
"""
import argparse
import hashlib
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
from src.agents import llm_pd  # noqa: E402
from src.models.pd_grid import PDGridModel  # noqa: E402

SEED = 123
SIM_SEEDS = [42, 43, 44, 45, 46]
REPS = 4          # fresh-draw runs per seed
N_PERM = 10_000
N_AGENTS = 400    # 20 x 20 grid
RUNS = os.path.join(ROOT, "data/runs/five_simulation/PD_CV_outputs")
RUN_INDEX = os.path.join(ROOT, "analysis/derived/run_index.csv")
OUT = os.path.join(ROOT, "analysis/derived/robustness")
CACHING = os.path.join(ROOT, "analysis/derived/caching")
TABLES = os.path.join(ROOT, "analysis/tables")
COOP, DEF = "COOPERATE", "DEFECT"
ARMS = ["calculator", "reasoner", "roleplayer"]
VARIANTS = ["baseline", "rationale_first", "label_swap", "goal", "no_beliefs", "nowak_may"]
BASELINE_SET = dict(payoff_matrix={"CC": 3, "CD": 0, "DC": 5, "DD": 1}, self_interaction=False,
                    initial_cooperation_prob=0.5)
NOWAK_MAY_SET = dict(payoff_matrix={"CC": 1, "CD": 0, "DC": 1.85, "DD": 0}, self_interaction=True,
                     initial_cooperation_prob=0.9)
BASE_MAPPING = llm_pd._SURFACE_TO_CANONICAL  # folders without run_info.json (gpt_pd, deepseek_drift_pd)
# model ids as written in run_info.json by scripts/run_spd_robustness.sh
MODEL_LABELS = {"gpt-5.4-mini-2026-03-17": "GPT", "deepseek-v4-flash": "DeepSeek",
                "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
                "google/gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite", "qwen/qwen3.8-27b": "Qwen3.8 27B"}
MODEL_ORDER = ["Classic"] + list(MODEL_LABELS.values())
FRAMING = {"classic": "Rule-based", "calculator": "Calculator", "reasoner": "Reasoner", "roleplayer": "Role-player"}
VARIANT_TEX = {"baseline": "Baseline", "rationale_first": "Rationale first", "label_swap": "Labels swapped",
               "goal": "Goal flipped", "no_beliefs": "No beliefs", "nowak_may": "Nowak--May"}
ACTION_TEX = {COOP: "Cooperate", DEF: "Defect"}
ri = pd.read_csv(RUN_INDEX)


def five_seed(game, arm, provider):
    r = ri[(ri.game == game) & (ri.agent_type == arm) & (ri.provider == provider)
           & (ri.batch == "five_seed") & (~ri.excluded_duplicate.astype(bool))]
    assert len(r) == 5, f"{game}/{arm}/{provider}: {len(r)} runs"
    return list(r.sort_values("seed")[["run_id", "seed"]].itertuples(index=False, name=None))


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"wrote {os.path.relpath(os.path.join(OUT, name), ROOT)}")
    print(df.to_string(index=False, max_rows=80), "\n", flush=True)


def flip(a):
    assert a in (COOP, DEF), a
    return DEF if a == COOP else COOP


# ---------------------------------------------------------------- loading fresh-draw folders
def lenient(raw, mapping):
    """Read the action field even when the JSON is malformed. mapping is surface label -> canonical."""
    m = re.search(r'"action"\s*:\s*"([^"]+)"', raw or "")
    if not m or m.group(1) not in mapping:
        return ""
    return mapping[m.group(1)]


def load_folder(folder):
    """items, raw draws with action_lenient, run_info (None for the older folders without one)."""
    for f in ["items.csv", "raw.jsonl"]:
        assert os.path.exists(os.path.join(folder, f)), f"missing {os.path.join(folder, f)}"
    items = pd.read_csv(os.path.join(folder, "items.csv"))
    raw = pd.read_json(os.path.join(folder, "raw.jsonl"), lines=True)
    info = None
    mapping = BASE_MAPPING
    info_path = os.path.join(folder, "run_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        assert info["game"] == "pd", f"{folder} is not an SPD folder"
        mapping = info["surface_to_canonical"]
        assert set(mapping) == set(items.arm), f"{folder} mapping arms differ from the items"
        for arm, m in mapping.items():
            assert sorted(m.values()) == [COOP, DEF], f"{folder} bad surface mapping for {arm}"
    assert items.item_id.is_unique and set(raw.item_id) <= set(items.item_id), f"{folder} item ids do not line up"
    assert not raw.duplicated(["item_id", "temperature", "draw"]).any(), f"{folder} has duplicate draws"
    raw["raw"] = raw.raw.fillna("").astype(str)
    raw["action_lenient"] = [lenient(r, mapping[a]) for r, a in zip(raw.raw, raw.arm)]
    return items, raw, info, mapping


def situation_rates(items, raw, label, allow_empty=False):
    """One row per situation. Cooperation share among readable draws, unreadable share, modal answer.
    allow_empty (conditions part only) leaves coop_share blank for a situation with no readable draw
    instead of stopping, so the caller can skip that framing and still write the other results."""
    g = raw.groupby("item_id").agg(draws=("draw", "size"), readable=("action_lenient", lambda x: int((x != "").sum())),
                                   n_coop=("action_lenient", lambda x: int((x == COOP).sum()))).reset_index()
    s = items.drop(columns="prompt", errors="ignore").merge(g, on="item_id", how="left", validate="one_to_one")
    assert s.draws.notna().all(), f"{label} has situations with no draws"
    assert allow_empty or (s.readable > 0).all(), (f"{label} has situations with no readable draw\n"
                                                   + s[s.readable == 0][["arm", "own", "coop_count", "best"]].to_string())
    s["coop_share"] = (s.n_coop / s.readable).where(s.readable > 0)
    s["unreadable_share"] = 1 - s.readable / s.draws
    s["modal_answer"] = np.where(s.readable == 0, "", np.where(s.coop_share > 0.5, COOP, DEF))
    assert s.coop_share.dropna().between(0, 1).all()
    return s


# situations with no readable draw, found by the conditions part. main exits 1 if any, after all parts ran
NO_READABLE = []
NO_READABLE_COLS = ["folder", "model", "variant", "temperature", "arm", "own", "coop_count", "best", "draws"]


# ---------------------------------------------------------------- simulation
class _Stats:
    unseen = 0
    total = 0


def simulate(seed, settings, mode=None, prob=None, rng=None, unseen_ok=False, steps=100):
    """One 20 x 20 run. mode None is the classic imitate-best rule. Otherwise each decision cooperates
    with probability prob[(own, cooperating neighbors, best neighbor's action)]. Probabilities 0 and 1
    give a deterministic (modal) replay. Returns the model-level series, one row per step."""
    if mode is None:
        m = PDGridModel(width=20, height=20, agent_type="classic", seed=seed, **settings)
    else:
        def decide(self):
            obs = self.get_local_observation()
            k = (self.action, obs["coop_count"], obs["strategy_of_neighbor_with_highest_payoff"])
            _Stats.total += 1
            if k in prob:
                self.next_action = COOP if rng.random() < prob[k] else DEF
            else:  # unseen situation. Keep the previous action, as the simulation does on a parse failure
                _Stats.unseen += 1
                assert unseen_ok, f"situation {k} is not in the sampled state space ({mode})"
                self.next_action = self.action
        llm_pd.LLMPDAgent.decide = decide
        m = PDGridModel(width=20, height=20, agent_type="llm", mode=mode, llm_provider=object(), seed=seed, **settings)
    assert len([a for a in m.agents if hasattr(a, "action")]) == N_AGENTS
    for _ in range(steps):
        m.step()
    ts = m.datacollector.get_model_vars_dataframe().reset_index(drop=True)
    assert len(ts) == steps and ts.cooperation_rate.between(0, 1).all()
    return ts


def random_benchmark(tail_coop):
    """Clustering expected if cooperators were placed at random, (C - 1) / (N - 1), at the tail mean."""
    return max(tail_coop * N_AGENTS - 1, 0.0) / (N_AGENTS - 1)


def prob_table(s, arm):
    sub = s[s.arm == arm]
    assert len(sub) > 0, f"no situations for {arm}"
    return {(r.own, int(r.coop_count), r.best): float(r.coop_share) for r in sub.itertuples()}


# ---------------------------------------------------------------- 1. probs
def resample_folders(root):
    out = []
    for sub, provider, model in [("gpt_pd", "openai", "GPT"), ("deepseek_drift_pd", "deepseek", "DeepSeek")]:
        folder = os.path.join(root, sub)
        if os.path.exists(os.path.join(folder, "raw.jsonl")):
            out.append((folder, provider, model))
        else:
            print(f"NOTE. {folder} not found, {model} left out")
    return out


def cached_cells(arm, provider):
    """Fig. 3A cells. P(cooperate | own last action, best neighbor's action), steps 51-100, parse
    failures dropped, pooled over the five seeds (analysis/R/07_decision_rules.R, pd_trans)."""
    parts = []
    for rid, seed in five_seed("pd", arm, provider):
        p = pd.read_parquet(os.path.join(RUNS, rid, "agent_panel.parquet"))
        p = p[~p.parse_failed.fillna(False).astype(bool) & p.step.between(51, 100)]
        parts.append(p[["action_before", "best_neighbor_action", "action"]])
    p = pd.concat(parts)
    assert len(p) > 0
    g = (p.assign(c=(p.action == COOP)).groupby(["action_before", "best_neighbor_action"])
          .agg(cached_decisions_steps51_100=("c", "size"), cached_coop_steps51_100=("c", "mean")).reset_index())
    return g.rename(columns={"action_before": "own", "best_neighbor_action": "best"})


def part_probs(resample_root):
    folders = resample_folders(resample_root)
    if not folders:
        print("NOTE. probs skipped, no resample folders under --resample-root")
        return
    sit, cells = [], []
    for folder, provider, model in folders:
        items, raw, info, mapping = load_folder(folder)
        # cached_action and n_cached_decisions must come from this model's own archived panels
        assert info is None or info["panel_provider"] == provider, \
            f"{folder} was built from the {info['panel_provider']} panels, not the {provider} panels"
        assert set(raw.provider) == {provider}, f"{folder} draws are not from {provider}"
        s = situation_rates(items, raw, model)
        assert s.n_cached_decisions.notna().all() and (s.n_cached_decisions > 0).all(), \
            f"{folder} was not sampled from the archived states"
        requested = ", ".join(sorted(raw.model.astype(str).unique()))
        temps = ", ".join(f"{t:g}" for t in sorted(raw.temperature.unique()))
        served = ", ".join(sorted(raw.served_model.fillna("unknown").astype(str).unique()))
        s.insert(0, "model", model)
        sit.append(s[["model", "arm", "own", "coop_count", "best", "cached_action", "n_cached_decisions",
                      "draws", "readable", "coop_share", "unreadable_share"]])
        for arm in ARMS:
            sub = s[s.arm == arm]
            assert len(sub) > 0, f"{model}/{arm} has no situations"
            fresh = (sub.assign(w=sub.n_cached_decisions * sub.coop_share)
                        .groupby(["own", "best"])
                        .agg(situations=("item_id", "size"), archived_decisions=("n_cached_decisions", "sum"),
                             readable_draws=("readable", "sum"), w=("w", "sum")).reset_index())
            fresh["fresh_coop"] = fresh.w / fresh.archived_decisions
            c = fresh.drop(columns=["w"]).merge(cached_cells(arm, provider), on=["own", "best"],
                                                      how="outer", validate="one_to_one")
            # every cell that occurs in steps 51-100 must have been resampled
            assert c.fresh_coop.notna().all(), f"{model}/{arm} has a cached cell with no fresh draws"
            c.insert(0, "arm", arm)
            c.insert(0, "provider", provider)
            c.insert(0, "model", model)
            c["requested_model"] = requested
            c["served_models"] = served
            c["temperatures"] = temps
            cells.append(c)
    cells = pd.concat(cells, ignore_index=True)
    assert cells.fresh_coop.between(0, 1).all()
    # the cached column must equal the file behind Fig. 3A
    fig = os.path.join(ROOT, "analysis/derived/pd_transition_rule.csv")
    if os.path.exists(fig):
        t = pd.read_csv(fig).rename(columns={"agent_type": "arm", "action_before": "own", "best_neighbor_action": "best"})
        chk = cells.dropna(subset=["cached_coop_steps51_100"]).merge(t, on=["arm", "provider", "own", "best"],
                                                                      how="left", validate="one_to_one")
        assert chk.p_coop.notna().all(), "a cached cell is missing from pd_transition_rule.csv"
        assert np.allclose(chk.cached_coop_steps51_100, chk.p_coop) and (chk.cached_decisions_steps51_100 == chk.n).all(), \
            "cached cells differ from analysis/derived/pd_transition_rule.csv"
        print(f"cached cells equal analysis/derived/pd_transition_rule.csv ({len(chk)} cells)")
    else:
        print("NOTE. analysis/derived/pd_transition_rule.csv not found, cached cells not cross-checked")
    save(pd.concat(sit, ignore_index=True).round(6), "probs_by_situation.csv")
    save(cells.round(6), "probs_by_cell.csv")


# ---------------------------------------------------------------- 2. perm
def part_perm(resample_root):
    folders = resample_folders(resample_root)
    if len(folders) != 2:
        print("NOTE. perm skipped, it needs both gpt_pd and deepseek_drift_pd under --resample-root")
        return
    runs = []
    for folder, provider, model in folders:
        items, raw, info, mapping = load_folder(folder)
        s = situation_rates(items, raw, model)
        for arm in ARMS:
            prob = prob_table(s, arm)
            seeds = [seed for _, seed in five_seed("pd", arm, provider)]
            assert seeds == SIM_SEEDS, f"{provider}/{arm} seeds {seeds}"
            rng = np.random.default_rng(SEED)  # one stream per model and framing, as in 07
            _Stats.unseen = _Stats.total = 0
            for seed in seeds:
                for rep in range(REPS):
                    ts = simulate(seed, BASELINE_SET, arm, prob, rng, unseen_ok=True)
                    runs.append(dict(model=model, provider=provider, arm=arm, seed=seed, rep=rep,
                                     tail_cooperation=ts.cooperation_rate[50:].mean()))
            print(f"{model}/{arm} unseen share {_Stats.unseen / _Stats.total:.5f}", flush=True)
            # same numbers as 07's resample part, when its CSV comes from the same draws
            p07 = os.path.join(CACHING, f"resample_{'gpt' if provider == 'openai' else 'deepseek'}_pd_replay.csv")
            if os.path.exists(p07):
                r07 = pd.read_csv(p07).set_index("arm").loc[arm]
                if int(r07.draws_per_situation) == int(s.draws.min()):
                    mine = np.mean([r["tail_cooperation"] for r in runs[-len(seeds) * REPS:]])
                    assert abs(mine - r07.fresh_draw_cooperation) < 1e-4, \
                        f"{model}/{arm} fresh-draw replay {mine:.4f} differs from 07's {r07.fresh_draw_cooperation:.4f}"
                    print(f"{model}/{arm} fresh-draw replay equals 07's ({os.path.basename(p07)})")
                else:
                    print(f"NOTE. {model}/{arm} not cross-checked against 07, {os.path.basename(p07)} has "
                          f"{int(r07.draws_per_situation)} draws per situation and this folder {int(s.draws.min())}")
            else:
                print(f"NOTE. {model}/{arm} not cross-checked against 07, {os.path.basename(p07)} is absent")
    runs = pd.DataFrame(runs)
    save(runs.round(6), "perm_runs.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for arm in ARMS:
        a = runs[(runs.arm == arm) & (runs.model == "GPT")].tail_cooperation.values
        b = runs[(runs.arm == arm) & (runs.model == "DeepSeek")].tail_cooperation.values
        assert len(a) == len(b) == len(SIM_SEEDS) * REPS
        obs = a.mean() - b.mean()
        pooled = np.concatenate([a, b])
        perm = np.empty(N_PERM)
        for i in range(N_PERM):
            x = rng.permutation(pooled)
            perm[i] = x[:len(a)].mean() - x[len(a):].mean()
        rows.append(dict(arm=arm, runs_per_model=len(a), gpt_mean=a.mean(), gpt_min=a.min(), gpt_max=a.max(),
                         deepseek_mean=b.mean(), deepseek_min=b.min(), deepseek_max=b.max(), difference=obs,
                         permutations=N_PERM,
                         p_value=(1 + (np.abs(perm) >= abs(obs) - 1e-12).sum()) / (N_PERM + 1)))
    save(pd.DataFrame(rows).round(6), "perm_test.csv")


# ---------------------------------------------------------------- 3. conditions
def condition_folders(root):
    if not os.path.isdir(root):
        return []
    return [os.path.join(root, d) for d in sorted(os.listdir(root))
            if os.path.exists(os.path.join(root, d, "run_info.json"))]


def folder_meta(folder, info, raw, items):
    assert info["variant"] in VARIANTS, f"{folder} unknown variant {info['variant']}"
    assert len(info["temperatures"]) == 1, f"{folder} has more than one temperature"
    n_expected = len(items) * info["draws"]
    assert len(raw) == n_expected, f"{folder} is incomplete, {len(raw)} of {n_expected} draws. Rerun the runner to resume."
    assert set(items.variant) == {info["variant"]}, f"{folder} items and run_info disagree on the variant"
    model = MODEL_LABELS.get(info["model"])
    if model is None:
        print(f"NOTE. no label for model {info['model']}, using the id (add it to MODEL_LABELS)")
        model = info["model"]
    return dict(folder=os.path.basename(folder), model=model, model_id=info["model"], variant=info["variant"],
                temperature=float(info["temperatures"][0]))


def summarise_tail(tails):
    """tails is a list of per-run series (steps 51-100 already cut)."""
    coop = [t.cooperation_rate.mean() for t in tails]
    return dict(runs=len(tails), tail_cooperation=np.mean(coop), tail_min=min(coop), tail_max=max(coop),
                tail_clustering=np.mean([t.spatial_clustering.mean() for t in tails]),
                tail_mean_payoff=np.mean([t.mean_payoff.mean() for t in tails]),
                random_benchmark=random_benchmark(np.mean(coop)))


def part_conditions(root):
    folders = condition_folders(root)
    if not folders:
        print(f"NOTE. conditions skipped, no folder with run_info.json under {root}")
        return
    sit, rows = [], []
    # classic imitate-best rule under the two settings, five seeds
    for variant, settings in [("baseline", BASELINE_SET), ("nowak_may", NOWAK_MAY_SET)]:
        tails = []
        for seed in SIM_SEEDS:
            ts = simulate(seed, settings)
            if variant == "baseline":  # must reproduce the archived classic runs
                rid = dict((s, r) for r, s in five_seed("pd", "classic", "mock"))[seed]
                archived = pd.read_csv(os.path.join(RUNS, rid, "time_series.csv"))
                assert np.allclose(ts.cooperation_rate, archived.cooperation_rate.values[:100]), \
                    f"classic baseline seed {seed} does not reproduce the archived run"
            tails.append(ts[50:])
        r = dict(folder="", model="Classic", model_id="classic", variant=variant, temperature=np.nan, arm="classic")
        r.update(summarise_tail(tails))
        if variant == "nowak_may":
            assert 0.25 <= r["tail_cooperation"] <= 0.40, \
                f"classic Nowak-May tail cooperation {r['tail_cooperation']:.3f} is outside [0.25, 0.40]"
        rows.append(r)
    for folder in folders:
        items, raw, info, mapping = load_folder(folder)
        meta = folder_meta(folder, info, raw, items)
        settings = dict(payoff_matrix=info["payoff_matrix"], self_interaction=info["self_interaction"],
                        initial_cooperation_prob=info["initial_cooperation_prob"])
        assert settings == (NOWAK_MAY_SET if info["variant"] == "nowak_may" else BASELINE_SET), \
            f"{folder} settings {settings} are not the ones expected for {info['variant']}"
        s = situation_rates(items, raw, meta["folder"], allow_empty=True)
        for k, v in meta.items():  # items.csv already has variant, same value (asserted in folder_meta)
            s[k] = v
        sit.append(s[list(meta) + ["arm", "own", "coop_count", "best", "draws", "readable", "coop_share",
                                   "unreadable_share", "modal_answer"]])
        served = ", ".join(sorted(raw.served_model.fillna("unknown").astype(str).unique()))
        for arm in [a for a in ARMS if a in set(items.arm)]:
            sub = s[s.arm == arm]
            if info["states"] == "all":
                assert len(sub) == 32, f"{folder}/{arm} has {len(sub)} situations, expected 32"
            empty = sub[sub.readable == 0]
            if len(empty):  # no rate for these situations, so this framing cannot be replayed
                print(f"WARNING. {meta['folder']}/{arm} left out, {len(empty)} situation(s) have no readable draw. "
                      "Raise D and rerun the runner to add draws\n"
                      + empty[["own", "coop_count", "best", "draws"]].to_string(), flush=True)
                for e in empty.itertuples():
                    NO_READABLE.append(dict(folder=meta["folder"], model=meta["model"], variant=meta["variant"],
                                            temperature=meta["temperature"], arm=arm, own=e.own,
                                            coop_count=e.coop_count, best=e.best, draws=int(e.draws)))
                continue
            prob = prob_table(s, arm)
            modal = {k: float(p > 0.5) for k, p in prob.items()}  # an exact tie counts as defect, as in 07
            unseen_ok = info["states"] != "all"  # with the full state space an unseen situation is an error
            _Stats.unseen = _Stats.total = 0
            rng = np.random.default_rng(SEED)
            m_tail = [simulate(seed, settings, arm, modal, rng, unseen_ok).cooperation_rate[50:].mean()
                      for seed in SIM_SEEDS]
            rng = np.random.default_rng(SEED)  # one stream per folder and framing
            tails = [simulate(seed, settings, arm, prob, rng, unseen_ok)[50:]
                     for seed in SIM_SEEDS for _rep in range(REPS)]
            if info["states"] == "all":
                assert _Stats.unseen == 0
            r = dict(meta, arm=arm)
            r.update(summarise_tail(tails))
            r.update(modal_cooperation=np.mean(m_tail), modal_min=min(m_tail), modal_max=max(m_tail),
                     situations=len(sub), draws_per_situation=int(sub.draws.min()),
                     unreadable_share=1 - sub.readable.sum() / sub.draws.sum(),
                     unseen_decisions=_Stats.unseen, served_models=served)
            rows.append(r)
            print(f"{meta['folder']}/{arm} fresh {r['tail_cooperation']:.3f} modal {r['modal_cooperation']:.3f}", flush=True)
    save(pd.concat(sit, ignore_index=True).round(6), "conditions_by_situation.csv")
    save(pd.DataFrame(rows).round(6), "conditions_replay.csv")
    save(pd.DataFrame(NO_READABLE, columns=NO_READABLE_COLS), "conditions_no_readable.csv")


# ---------------------------------------------------------------- 4. rationales
# Which action does a rationale endorse? Each cue is a vote. A cue that speaks for a label votes for
# it. A cue that speaks against a label votes for the other one. Cues inside a concession do not
# count: a cue in a clause opened by although, while, if, unless, not, without and the like, and a cue for a
# label that is followed by "but" or "however" in the same sentence. The label with more votes
# wins, a tie goes to the last cue in the text (conclusions come last), and no cue means
# unclassifiable.
MENTION = {  # how each surface label appears in rationale prose
    "calculator": {"A": r"(?-i:\bA\b)", "B": r"(?-i:\bB\b)"},
    "reasoner": {"COOPERATE": r"\bcooperat(?:e|ing|ion)\b", "DEFECT": r"\bdefect(?:ing|ion)?\b"},
    "roleplayer": {"OPEN": r"\bopen(?:ing|ness)?\b", "CLOSE": r"\bclos(?:e|ed|ing|ure)\b"},
}
_FILL = r"(?:\s+(?:now|again|also|still|here|this round|clearly|strictly|weakly|currently))*"
_GOOD = (r"(?:best|better|safer|safest|strongest|stronger|dominant|payoff-dominant|payoff-maximizing|rational|"
         r"reasonable|preferable|optimal|beneficial|profitable|rewarding|higher-upside|higher-payoff|favorable|"
         r"robust|solid)")
_VERB = (r"(?:keep|stay with|stick with|choose|play|switch to|pick|select|repeat|continue with|continue to|"
         r"go with|stay|remain)")
_GAIN = (r"(?:improve|increase|maximize|convert|outperform|preserve|perform|produce|capture|avoid|protect|earn|"
         r"secure|yield(?! (?:a |another )?(?:poor|low|worse|little))|let (?:me|you|us)|have beaten)")
CUES_FOR = [  # __M__ is the label's mention
    r"\bI\s+(?:would|should|will|can|must)\s+(?:still\s+|again\s+|now\s+)?(?:" + _VERB + r"\s+)?__M__",
    r"\bI\s+(?:still\s+|again\s+|now\s+)?" + _VERB + r"\s+__M__",
    r"__M__" + _FILL + r"\s+(?:is|remains|appears|seems|looks|would be|should be|may be)\s+(?!not\b|too\b|unlikely\b|less\b)(?:[^.;,]{0,40}?\b)?" + _GOOD + r"\b",
    r"__M__" + _FILL + r"\s+(?:dominates|outperforms|maximizes|avoids|increases|preserves|improves|guarantees|protects|"
    r"helps|minimizes|lets (?:me|you|us)|is (?:also )?likely to\s+" + _GAIN + r"|reduces (?:the |my |our )?(?:risk|exposure|exploitation|vulnerability)|"
    r"(?:has|yields|gives|offers) (?:the|a)\s+(?:[\w-]+\s+)?(?:higher|better|best|highest|safer)|"
    r"gives (?:a|me|us) (?:good |better |real )?chance|"
    r"(?:should|can|will)\s+(?:still\s+|better\s+|at least\s+|continue to\s+)?" + _GAIN + r"|would\s+(?:let (?:me|you|us)|have beaten))",
    r"\b(?:favors?|favou?ring|prefers?|preferring)\s+__M__(?!\s+by\b)",
    _GOOD + r"\s+(?:[\w-]+\s+){0,2}(?:response|choice|action|move|strategy|option)\s+is\s+(?:still\s+)?(?:to\s+)?__M__",
]
CUES_AGAINST = [
    r"__M__" + _FILL + r"\s+(?:(?:would|might|could|may)\s+)?(?:risks?\b|be (?:too )?(?:exploited|exploitable)|get (?:0|zero)\b|expose (?:me|us|you)|"
    r"(?:reduce|lower|forfeit|sacrifice)\s+(?:my|our|total|overall)\b)",
    r"__M__" + _FILL + r"\s+is (?:also )?likely to\s+(?:be exploited|yield (?:a |another )?(?:poor|low|worse|little))",
]
CUES_BARE = {  # first-person present tense, e.g. "so I defect"
    "calculator": {},
    "reasoner": {"COOPERATE": r"\bI\s+cooperate\b", "DEFECT": r"\bI\s+defect\b"},
    "roleplayer": {"OPEN": r"\bI\s+open\b", "CLOSE": r"\bI\s+close\b"},
}
_SUBORDINATE = re.compile(r"\b(?:although|though|while|whereas|if|unless|until|whether|when|despite|not|no|without)\b", re.I)
_BUT = re.compile(r"\b(?:but|however)\b", re.I)


def endorsed_action(text, arm):
    """Surface label the rationale endorses, or '' when no cue is found."""
    labels = list(MENTION[arm])
    votes = []  # (position in text, label voted for)
    for i, lab in enumerate(labels):
        bare = [CUES_BARE[arm][lab]] if lab in CUES_BARE[arm] else []
        for pats, voted, is_for in [(CUES_FOR + bare, lab, True), (CUES_AGAINST, labels[1 - i], False)]:
            for pat in pats:
                for m in re.finditer(pat.replace("__M__", MENTION[arm][lab]), text, re.I):
                    sent_start = max(text.rfind(c, 0, m.start()) for c in ".;?!") + 1
                    clause_start = max(sent_start, text.rfind(",", 0, m.start()) + 1)
                    ends = [e for e in (text.find(c, m.end()) for c in ".;?!") if e >= 0]
                    sent_end = min(ends) if ends else len(text)
                    if _SUBORDINATE.search(text[clause_start:m.start()]):
                        continue
                    if is_for and _BUT.search(text[m.end():sent_end]):
                        continue
                    votes.append((m.start(), voted))
    votes = sorted(set(votes))
    if not votes:
        return ""
    n0 = sum(lab == labels[0] for _, lab in votes)
    n1 = len(votes) - n0
    if n0 != n1:
        return labels[0] if n0 > n1 else labels[1]
    return votes[-1][1]


def rationale_text(raw):
    try:
        d = json.loads(raw)
        return str(d.get("short_rationale") or "") if isinstance(d, dict) else ""
    except (ValueError, TypeError):
        m = re.search(r'"short_rationale"\s*:\s*"((?:[^"\\]|\\.)*)"', raw or "")
        return m.group(1) if m else ""


def validate_extractor():
    """30 hand-coded archived texts. The code endorses_defection means the text endorses the action
    not taken. Every other code means it endorses the action taken."""
    codes = pd.read_csv(os.path.join(ROOT, "analysis/python/pd_rationale_codes.csv"))
    inv_path = next((p for p in [os.path.join(ROOT, "analysis/derived/text/pd_rationale_inventory.csv"),
                                 os.path.join(ROOT, "data/derived_text/pd_rationale_inventory.csv")] if os.path.exists(p)), None)
    assert inv_path, "pd_rationale_inventory.csv not found (full archived texts and actions)"
    inv = pd.read_csv(inv_path)
    assert len(codes) == 30, f"{len(codes)} hand codes, expected 30"
    rows = []
    for r in codes.itertuples():
        hit = inv[(inv["mode"] == r.mode) & inv.text.str.startswith(r.text_prefix)]
        assert len(hit) == 1, f"hand-coded prefix matches {len(hit)} archived texts. {r.text_prefix!r}"
        h = hit.iloc[0]
        assert h.code == r.code and h.action in (COOP, DEF)
        truth = flip(h.action) if r.code == "endorses_defection" else h.action
        surface = endorsed_action(h.text, r.mode)
        extracted = BASE_MAPPING[r.mode][surface] if surface else "unclassifiable"
        rows.append(dict(mode=r.mode, code=r.code, action=h.action, hand_endorses=truth, extracted=extracted,
                         agree=truth == extracted, text=h.text))
    v = pd.DataFrame(rows)
    agreement = v.agree.mean()
    confusion = pd.crosstab(v.hand_endorses, v.extracted)
    print(f"rationale extractor agreement with the hand codes {int(v.agree.sum())} of {len(v)} = {agreement:.3f}")
    print(confusion.to_string(), "\n")
    assert agreement >= 0.8, f"extractor agreement {agreement:.3f} is below 0.8\n{confusion.to_string()}"
    save(v, "rationale_validation.csv")


def part_rationales(root):
    validate_extractor()
    todo = []
    for folder in condition_folders(root):
        with open(os.path.join(folder, "run_info.json")) as f:
            if json.load(f)["variant"] in ("baseline", "rationale_first"):
                todo.append(folder)
    if not todo:
        print(f"NOTE. no baseline or rationale_first folders under {root}, only the extractor validation was run")
        return
    rows = []
    for folder in todo:
        items, raw, info, mapping = load_folder(folder)
        meta, states = folder_meta(folder, info, raw, items), info["states"]
        raw = raw[raw.action_lenient != ""].copy()
        pref = []
        for text, arm in zip(raw.raw, raw.arm):
            surface = endorsed_action(rationale_text(text), arm)
            pref.append(mapping[arm][surface] if surface else "")
        raw["pref"] = pref
        for arm in [a for a in ARMS if a in set(raw.arm)]:
            sub = raw[raw.arm == arm]
            classified = sub[sub.pref != ""]
            contra = int((classified.pref != classified.action_lenient).sum())
            rows.append(dict(meta, states=states, arm=arm, readable_draws=len(sub),
                             classified=len(classified), unclassifiable_share=1 - len(classified) / len(sub),
                             contradictions=contra, contradiction_share=contra / len(sub)))
    save(pd.DataFrame(rows).round(6), "rationale_contradictions.csv")


# ---------------------------------------------------------------- 5. agreement
VALIDATION = os.path.join(ROOT, "analysis/python/validation")
# Hand codes. validation/hand_codes.csv is the coding log of the one coder (the author), deposited unchanged.
# HAND_CODES_SHA256 is the checksum of the deposited log, so a changed code fails loudly.
# Columns task, item, code, ts. One row per code entered. item is the item number in validation_blind.csv
# (tasks T1, T2a, T2b, T3) or in ic_validation_blind.csv (task T4, which numbers its items from 1 again).
#
# How each hand code maps to the rule label in the validation keys.
#   T1   CV calculator. The coder filled T1_pref_A_B_none, which option the rationale says is better.
#        Codes A, B, none. Compared with validation_key.stated_pref, the option the rules R1-R8 extract
#        (blank in the key = none). The key's `label` is NOT compared, because it also uses the action and
#        the sign of G - N, which the coder did not judge.
#   T2a  CV quiet decisions, first pass. Blind column T2_cites_arrest_risk_0_1. 1 = cites arrest risk.
#   T2b  CV quiet decisions, second pass. Blind column T2_cites_no_fellow_protesters_0_1. 1 = cites it.
#        The key stores the two machine features only crossed into one label, so the label is split back
#        (T2_FEATURES). Three comparisons are reported. Each feature on its own, and the four-way category
#        from the coder's two features against the key's label.
#   T3   PD census of distinct rationale texts. Codes 1-5 follow the order of the category table in
#        CODEBOOK.md, 1 Says the other option is better, 2 Misreads or miscalculates payoffs, 3 Follows
#        its own calculation, 4 Reciprocity, 5 Coordination, and 9 = none of these. This is not the order
#        in which the manuscript lists the PD categories (there Follows its own calculation comes last).
#        The CODEBOOK order is the one the coding session used (its scored file pairs code 3 with
#        Follows its own calculation), and Follows its own calculation applies only to defections.
#        Compared with validation_key.label.
#   T4   Crisis game. Codes 1-6 are the rows R1-R6 of the T4 table in CODEBOOK.md ("assigns one code 1-6
#        using the table above"). Compared with the number in ic_validation_key.rule.
# The keys hold the labels of the CURRENT rules. 04 and 06 --rekey refresh them after every rule change,
# and the rules for T1, T2 and T4 were revised after this coding. Agreement here is unweighted, one item
# one vote. It is therefore not the manuscript's headline measure, which weights items by stratum size
# and uses the labels before the revision. The pre-revision keys and the T1, T2 and T4 population labels
# are not in the repo. validation_key.csv does hold the T3 stratum sizes (decisions), and weighting T3
# by them gives the manuscript's 99.3%.
# The T3 rules were not revised, so for T3 the whole gap is the weighting. Nothing here is tuned to
# the manuscript's numbers. MANUSCRIPT holds them (percent agreement, weighted kappa) as written in the
# Validation paragraph of the manuscript's coding section, only to print them next to ours.
HAND_CODES_SHA256 = "9d41089d03d04c6c5bd0127d68d40f1a2a93ce853636444c163304637c4bc4b9"
MANUSCRIPT = {("T1", "option said to be better (A, B, none)"): (98.4, 0.97),
              ("T2", "category (two features crossed)"): (95.0, 0.04),
              ("T2", "cites arrest risk (0, 1)"): (97.8, np.nan),
              ("T2", "cites no fellow protesters (0, 1)"): (97.2, np.nan),
              ("T3", "PD category"): (99.3, 0.99),
              ("T4", "crisis-game reason (R1 to R6)"): (86.1, 0.72)}
T2_FEATURES = {"Arrest risk, no fellow protesters": (1, 1), "Arrest risk, other reasons": (1, 0),
               "No fellow protesters, no arrest risk": (0, 1), "Other or unclassified": (0, 0)}
T2_LABEL = {v: k for k, v in T2_FEATURES.items()}
T3_CODES = {"1": "Says the other option is better", "2": "Misreads or miscalculates payoffs",
            "3": "Follows its own calculation", "4": "Reciprocity", "5": "Coordination",
            "9": "Other or unclassified"}
T4_RULES = {"R1": "Misreads own strength", "R2": "Misreads the rules", "R3": "Bluffs openly",
            "R4": "Deterrence or bargaining leverage", "R5": "Keeps past signal or payoff",
            "R6": "Other or unclassified"}
VALID_CODES = {"T1": {"A", "B", "none"}, "T2a": {"0", "1"}, "T2b": {"0", "1"}, "T3": set(T3_CODES),
               "T4": {"1", "2", "3", "4", "5", "6"}}


def cohen_kappa(hand, rule):
    # unweighted Cohen's kappa for two label vectors over the union of their categories
    hand, rule = np.asarray(hand, dtype=str), np.asarray(rule, dtype=str)
    assert len(hand) == len(rule) and len(hand) > 0
    cats = sorted(set(hand) | set(rule))
    po = float((hand == rule).mean())
    pe = float(sum((hand == c).mean() * (rule == c).mean() for c in cats))
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def part_agreement():
    with open(os.path.join(VALIDATION, "hand_codes.csv"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert digest == HAND_CODES_SHA256, f"validation/hand_codes.csv is not the deposited coding log (sha256 {digest})"
    hand = pd.read_csv(os.path.join(VALIDATION, "hand_codes.csv"), dtype=str, keep_default_na=False)
    assert list(hand.columns) == ["task", "item", "code", "ts"], list(hand.columns)
    hand["item"] = hand.item.astype(int)
    assert not hand.duplicated(["task", "item"]).any(), "an item is coded twice within a task"
    assert set(hand.task) == set(VALID_CODES), sorted(set(hand.task))
    for task, codes in VALID_CODES.items():
        bad = set(hand.code[hand.task == task]) - codes
        assert not bad, f"{task}: unexpected hand codes {bad}"
    key = pd.read_csv(os.path.join(VALIDATION, "validation_key.csv"), dtype={"stated_pref": str}, keep_default_na=False)
    ic_key = pd.read_csv(os.path.join(VALIDATION, "ic_validation_key.csv"), keep_default_na=False)
    assert key.item.is_unique and ic_key.item.is_unique
    assert set(key.task) == {"T1", "T2", "T3"} and set(ic_key.task) == {"T4"}

    def coded(task, k):  # the key rows of one task with the hand code joined on, every item coded exactly once
        h = hand[hand.task == task].set_index("item").code
        assert set(h.index) == set(k.item), (f"{task}: hand-coded items and key items differ, "
                                             f"{len(set(h.index) ^ set(k.item))} items on one side only")
        return k.assign(hand=k.item.map(h))

    pairs = []  # (task, judgment compared, hand labels, rule labels)
    # T1. option the rationale says is better
    t1 = coded("T1", key[key.task == "T1"])
    assert set(t1.stated_pref) <= {"A", "B", ""}, set(t1.stated_pref)
    pairs.append(("T1", "option said to be better (A, B, none)", t1.hand, t1.stated_pref.replace("", "none")))
    # T2. two binary features and their four-way category
    t2 = key[key.task == "T2"]
    assert set(t2.label) <= set(T2_FEATURES), set(t2.label)
    t2 = coded("T2a", t2).rename(columns={"hand": "hand_risk"})
    t2 = coded("T2b", t2).rename(columns={"hand": "hand_alone"})
    hand_category = [T2_LABEL[(int(a), int(b))] for a, b in zip(t2.hand_risk, t2.hand_alone)]
    pairs.append(("T2", "category (two features crossed)", pd.Series(hand_category), t2.label))
    pairs.append(("T2", "cites arrest risk (0, 1)", t2.hand_risk, t2.label.map(lambda l: str(T2_FEATURES[l][0]))))
    pairs.append(("T2", "cites no fellow protesters (0, 1)", t2.hand_alone,
                  t2.label.map(lambda l: str(T2_FEATURES[l][1]))))
    # T3. PD category of each distinct text
    t3 = coded("T3", key[key.task == "T3"])
    assert set(t3.label) <= set(T3_CODES.values()), set(t3.label)
    pairs.append(("T3", "PD category", t3.hand.map(T3_CODES), t3.label))
    # T4. crisis-game reason
    t4 = coded("T4", ic_key)
    assert all(T4_RULES[r] == l for r, l in zip(t4.rule, t4.label)), "ic_validation_key rule and label disagree"
    pairs.append(("T4", "crisis-game reason (R1 to R6)", t4.hand.map(lambda c: T4_RULES["R" + c]), t4.label))

    rows = []
    for task, judgment, h, r in pairs:
        h, r = np.asarray(h, dtype=str), np.asarray(r, dtype=str)
        print(f"{task}, {judgment}. Rows are the rule label, columns the hand code")
        print(pd.crosstab(pd.Series(r, name="rule"), pd.Series(h, name="hand")).to_string(), "\n")
        rows.append(dict(task=task, judgment=judgment, items=len(h), agree=int((h == r).sum()),
                         raw_agreement=float((h == r).mean()), kappa=cohen_kappa(h, r),
                         hand_categories=len(set(h)), rule_categories=len(set(r)),
                         manuscript_agreement_weighted=MANUSCRIPT[(task, judgment)][0] / 100,
                         manuscript_kappa_weighted=MANUSCRIPT[(task, judgment)][1]))
    out = pd.DataFrame(rows)
    assert len(out) == len(MANUSCRIPT)
    assert out["items"].tolist() == [len(t1), len(t2), len(t2), len(t2), len(t3), len(t4)]
    assert len(hand) == len(t1) + 2 * len(t2) + len(t3) + len(t4), "hand codes left over after matching to the keys"
    save(out.round(6), "coding_agreement.csv")


# ---------------------------------------------------------------- 6. tables
def tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def variant_tex(variant, model, temperature):
    v = VARIANT_TEX[variant]
    if model == "DeepSeek" and temperature == 1:  # the one DeepSeek folder not at temperature 0
        v += ", temperature 1"
    return v


def table_conditions(path):
    # Two floats, because all 19 conditions do not fit one page. Table (a) holds the rule-based rows, GPT and
    # DeepSeek. Table (a, continued) holds the models queried through OpenRouter.
    c = pd.read_csv(path)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    c["mo"] = c.model.map(order).fillna(len(order))
    c["vo"] = c.variant.map({v: i for i, v in enumerate(VARIANTS)})
    c["ao"] = c.arm.map({a: i for i, a in enumerate(["classic"] + ARMS)})
    c = c.sort_values(["mo", "model", "vo", "temperature", "ao"])
    first = c[c.model.isin(["Classic", "GPT", "DeepSeek"])]
    second = c[~c.model.isin(["Classic", "GPT", "DeepSeek"])]
    assert len(first) + len(second) == len(c)
    llm = c[c.model != "Classic"]
    omitted = ""
    nr_path = os.path.join(OUT, "conditions_no_readable.csv")
    if os.path.exists(nr_path):
        nr = pd.read_csv(nr_path)
        if len(nr):
            left = sorted({f"{tex(r.model)} {variant_tex(r.variant, r.model, r.temperature).lower()} {FRAMING[r.arm].lower()}"
                           for r in nr.itertuples()})
            omitted = ("Left out because at least one situation had no readable draw, "
                       + "; ".join(left) + " (situations in \\texttt{conditions\\_no\\_readable.csv}). ")
    draws = sorted(llm.draws_per_situation.astype(int).unique())

    def served_text(rows):
        return "; ".join(f"{tex(m)} (" + ", ".join(r"\texttt{" + tex(i) + "}" for i in
                                                     sorted(set(", ".join(g.served_models).split(", ")))) + ")"
                         for m, g in rows[rows.model != "Classic"].groupby("model", sort=False))

    def body(rows):
        out, last = [], (None, None)
        for r in rows.itertuples():
            v = variant_tex(r.variant, r.model, r.temperature)
            m_cell = tex(r.model) if r.model != last[0] else ""
            v_cell = v if (r.model, v) != last else ""
            last = (r.model, v)
            if r.model == "Classic":
                out.append(f"{'Rule-based' if m_cell else ''} & {v_cell} & & {r.tail_cooperation:.3f} [{r.tail_min:.3f}, "
                           f"{r.tail_max:.3f}] & & \\\\")
            else:
                out.append(f"{m_cell} & {v_cell} & {FRAMING[r.arm]} & {r.tail_cooperation:.3f} [{r.tail_min:.3f}, "
                           f"{r.tail_max:.3f}] & {r.modal_cooperation:.3f} & {r.unreadable_share:.3f} \\\\")
        return out

    head = [r"\begin{tabular}{lllrrr}", r"\hline",
            r" & & & \multicolumn{2}{c}{Cooperation, steps 51--100} & \\",
            r"Model & Condition & Framing & Fresh draws & Modal & Unreadable \\", r"\hline"]
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{\textbf{SPD under alternative prompts, payoffs and models.} "
             r"For every condition we queried each of the 32 possible situations per framing (own last action, "
             r"number of cooperating neighbors, best neighbor's action) "
             + (f"{draws[0]} times" if len(draws) == 1 else f"{draws[0]} to {draws[-1]} times")
             + r" without a cache and replayed the 20 by 20 grid for 100 steps. \emph{Fresh draws} draws every "
             r"decision from its situation's fresh cooperation rate (seeds 42--46, four runs per seed, range across "
             r"runs in brackets, 20 runs per model row and five per rule-based row). \emph{Modal} uses each situation's most common answer (five seeds, an exact "
             r"tie counts as defection). "
             r"Cooperation is the mean share of cooperators in steps 51--100. \emph{Unreadable} is the share of draws "
             r"with no readable action, which are excluded. Nowak--May rows use payoffs $R=1$, $T=1.85$, $S=P=0$, one "
             r"game against oneself, and 10\% initial defectors. All other rows use the main-text payoffs and 50\% "
             r"initial cooperators. Rule-based rows are the classic imitate-best rule on the same five seeds. "
             r"GPT ran at the provider default, because its API accepts no temperature setting. DeepSeek ran at "
             r"temperature 0 unless noted. Models served were " + served_text(first) + r". "
             r"Three further models are in table~\ref{tab:spd-conditions-b}. " + omitted +
             r"Values are in \texttt{analysis/derived/robustness/conditions\_replay.csv}.}",
             r"\label{tab:spd-conditions}", r"\scriptsize"] + head + body(first) + [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    if len(second):
        lines += [r"\begin{table}[H]", r"\centering",
                  r"\caption{\textbf{SPD under alternative prompts, payoffs and models, continued.} "
                  r"Three further models queried through OpenRouter, with the definitions of "
                  r"table~\ref{tab:spd-conditions}. These models were requested at temperature 1, and OpenRouter "
                  r"drops the setting for a model that does not accept it, so temperature 1 is the request and not a "
                  r"confirmed setting. Models served were " + served_text(second) + r". "
                  r"Values are in \texttt{analysis/derived/robustness/conditions\_replay.csv}.}",
                  r"\label{tab:spd-conditions-b}", r"\scriptsize"] + head + body(second) + [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return lines


def table_probs(path):
    c = pd.read_csv(path)
    sit = pd.read_csv(os.path.join(OUT, "probs_by_situation.csv"))
    draws = " and ".join(f"{int(g.draws.min())} per situation for {m}" for m, g in sit.groupby("model", sort=False))
    served = ""
    for m, g in c.groupby("model", sort=False):
        assert g.requested_model.nunique() == 1 and g.served_models.nunique() == 1
        req, srv = g.requested_model.iloc[0], g.served_models.iloc[0]
        temp = "the provider default temperature" if m == "GPT" else f"temperature {g.temperatures.iloc[0]}"
        served += f"{m} draws came from \\texttt{{{tex(srv)}}} at {temp}. "
        if srv != req:  # the provider now serves another model under the archived name
            served += (f"The provider now serves it under the archived model name \\texttt{{{tex(req)}}}, so the {m} fresh draws "
                       "are not from the model version behind the cached runs. ")
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{\textbf{Choice probabilities from fresh draws and from the cached runs.} "
             r"Probability of cooperating by own last action and the best-scoring neighbor's last action. "
             r"\emph{Fresh} re-queries every archived situation without the cache (" + draws + r") and averages "
             r"the situations in a cell, weighted by how many archived decisions each situation accounts for over "
             r"steps 1--100, because the archive stores no count by step. " + served +
             r"\emph{Cached} is the share of cooperating decisions in steps 51--100 of the archived runs, where each "
             r"situation always received the same stored answer. A dash marks a cell that did not occur in steps "
             r"51--100. Unreadable draws are excluded. "
             r"Values are in \texttt{analysis/derived/robustness/probs\_by\_cell.csv}.}",
             r"\label{tab:spd-probs}", r"\small",
             r"\begin{tabular}{llllrrrr}", r"\hline",
             r" & & Own last & Best neighbor's & & & \multicolumn{2}{c}{Cached, steps 51--100} \\",
             r"Model & Framing & action & action & Situations & Fresh & Cooperation & Decisions \\", r"\hline"]
    c["ao"] = c.arm.map({a: i for i, a in enumerate(ARMS)})
    c["mo"] = c.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    last = (None, None)
    for r in c.sort_values(["mo", "ao", "own", "best"]).itertuples():
        m_cell = r.model if r.model != last[0] else ""
        a_cell = FRAMING[r.arm] if (r.model, r.arm) != last else ""
        last = (r.model, r.arm)
        cached = (f"{r.cached_coop_steps51_100:.3f} & {int(r.cached_decisions_steps51_100):,}".replace(",", "{,}")
                  if pd.notna(r.cached_coop_steps51_100) else "-- & --")
        lines.append(f"{m_cell} & {a_cell} & {ACTION_TEX[r.own]} & {ACTION_TEX[r.best]} & {int(r.situations)} & "
                     f"{r.fresh_coop:.3f} & {cached} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    perm_path = os.path.join(OUT, "perm_test.csv")
    if os.path.exists(perm_path):  # permutation test reported under the table, same data
        p = pd.read_csv(perm_path)
        lines += ["", r"\vspace{0.5em}", r"\begin{tabular}{lrrrr}", r"\hline",
                  r" & \multicolumn{2}{c}{Fresh-draw cooperation, steps 51--100} & & Permutation \\",
                  r"Framing & GPT & DeepSeek & Difference & $p$ \\", r"\hline"]
        for r in p.itertuples():
            lines.append(f"{FRAMING[r.arm]} & {r.gpt_mean:.3f} [{r.gpt_min:.3f}, {r.gpt_max:.3f}] & {r.deepseek_mean:.3f} "
                         f"[{r.deepseek_min:.3f}, {r.deepseek_max:.3f}] & {r.difference:.3f} & {r.p_value:.4f} \\\\")
        lines += [r"\hline", r"\end{tabular}"]
        i = next(k for k, l in enumerate(lines) if l.startswith(r"\caption") and "spd" not in l and "Choice probabilities" in l)
        lines[i] = lines[i].replace(
            r"Values are in",
            r"The lower panel replays the grid with every decision drawn from these fresh rates "
            f"({int(p.runs_per_model.iloc[0])} runs per model and framing, range in brackets) and tests the GPT minus "
            "DeepSeek difference in mean cooperation with a two-sample permutation test ("
            + f"{int(p.permutations.iloc[0]):,}".replace(",", "{,}") + f" permutations, seed {SEED}). The runs vary "
            "only through replay noise around fixed rate tables. The test does not carry the sampling error of the "
            "rates or the change in the served DeepSeek model, so it is not a test of the two models' "
            "underlying propensities. Values are in")
        lines[i] = lines[i].replace(r"probs\_by\_cell.csv}", r"probs\_by\_cell.csv} and \texttt{perm\_test.csv}")
    else:
        print("NOTE. lower panel of table (b) left out, perm_test.csv is absent (run --parts perm)")
    return lines + [r"\end{table}", ""]


def table_rationales(path):
    c = pd.read_csv(path)
    val = pd.read_csv(os.path.join(OUT, "rationale_validation.csv"))
    c["mo"] = c.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(len(MODEL_ORDER))
    c["ao"] = c.arm.map({a: i for i, a in enumerate(ARMS)})
    n_arm = val["mode"].value_counts()
    absent = [FRAMING[a].lower() for a in ARMS if a not in n_arm.index]
    val_cover = (" and ".join(f"{int(n_arm[a])} {FRAMING[a].lower()}" for a in ARMS if a in n_arm.index)
                 + f" texts, {int((val.action == COOP).sum())} of them written with a cooperating action. ")
    val_cover = "The hand-coded texts are " + val_cover
    n_contra = int((val.hand_endorses != val.action).sum())
    val_cover += (f"Only {n_contra} of them endorse the action not taken, so the extractor's accuracy on "
                  "contradictions rests on that many cases. ")
    if absent:
        val_cover += ("None is from the " + " or ".join(absent) + " framing, so the extractor is unchecked on "
                      + " and ".join(absent) + " rationales. ")
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{\textbf{Rationales that endorse the action not taken, with the rationale written after or "
             r"before the action.} In the baseline prompt the response format asks for the action and then a short "
             r"rationale. \emph{Rationale first} reverses that order and changes nothing else. A pattern-based "
             r"extractor reads which action each rationale endorses. It agreed with the hand codes on "
             f"{int(val.agree.sum())} of {len(val)} archived rationale texts, which were also used to write the "
             r"patterns, so this is an in-sample figure. " + val_cover +
             r"\emph{Contradicts} is the share of readable draws whose rationale endorses the other action. "
             r"\emph{Unclear} is the share with no extractable preference. $N$ is the number of readable draws. "
             r"Values are in \texttt{analysis/derived/robustness/rationale\_contradictions.csv}.}",
             r"\label{tab:spd-rationales}", r"\small",
             r"\begin{tabular}{llrrrrrr}", r"\hline",
             r" & & \multicolumn{3}{c}{Baseline} & \multicolumn{3}{c}{Rationale first} \\",
             r"Model & Framing & $N$ & Contradicts & Unclear & $N$ & Contradicts & Unclear \\", r"\hline"]
    last = None
    for (mo, model, temp, ao, arm), g in c.groupby(["mo", "model", "temperature", "ao", "arm"], sort=True):
        name = tex(model) + (", temperature 1" if model == "DeepSeek" and temp == 1 else "")
        cells = []
        for variant in ["baseline", "rationale_first"]:
            r = g[g.variant == variant]
            assert len(r) <= 1, f"two {variant} folders for {model} at temperature {temp}"
            cells.append(f"{int(r.readable_draws.iloc[0])} & {r.contradiction_share.iloc[0]:.3f} & "
                         f"{r.unclassifiable_share.iloc[0]:.3f}" if len(r) else "-- & -- & --")
        lines.append(f"{name if name != last else ''} & {FRAMING[arm]} & {cells[0]} & {cells[1]} \\\\")
        last = name
    return lines + [r"\hline", r"\end{tabular}", r"\end{table}", ""]


def table_agreement(path):
    c = pd.read_csv(path)
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{\textbf{Agreement between the hand codes and the rule-based codebook.} One author coded "
             f"every item of the validation samples blind to the rule labels ({int(c.groupby('task')['items'].first().sum())} "
             r"items). T1 is the option an EMCV calculator rationale says is better. T2 is two features of "
             r"quiet EMCV decisions, also crossed into the four reason categories. T3 is the reason category "
             r"of each distinct SPD rationale. T4 is the reason for overstating strength in the crisis "
             r"game. \emph{Agreement} is the share of items with the same code and $\kappa$ is Cohen's $\kappa$. "
             r"The \emph{unweighted} columns count every item once and use the rule labels of the codebook as "
             r"deposited. The \emph{main text} columns repeat the figures reported in the main text, which weight "
             r"each item by the number of decisions its stratum represents and use the rule labels in force when "
             r"the items were coded. The rules for T1, T2 and T4 were revised after the coding. The rules for T3 "
             r"were not, so the T3 difference comes from the weights alone. The unweighted figures for T1, T2 and "
             r"T4 are therefore in-sample checks of the revised rules, not independent validations. A dash marks "
             r"a figure the main text "
             r"does not report. "
             r"The hand codes are in \texttt{analysis/python/validation/hand\_codes.csv}. "
             r"Values are in \texttt{analysis/derived/robustness/coding\_agreement.csv}.}",
             r"\label{tab:coding-agreement}", r"\small",
             r"\begin{tabular}{llrrrrrr}", r"\hline",
             r" & & & \multicolumn{3}{c}{Unweighted} & \multicolumn{2}{c}{Main text} \\",
             r"Task & Judgment & Items & Agree & Agreement & $\kappa$ & Agreement & $\kappa$ \\", r"\hline"]
    last = None
    for r in c.itertuples():
        kappa = f"{r.kappa:.2f}" if pd.notna(r.kappa) else "--"
        ms_kappa = f"{r.manuscript_kappa_weighted:.2f}" if pd.notna(r.manuscript_kappa_weighted) else "--"
        lines.append(f"{r.task if r.task != last else ''} & {tex(r.judgment[0].upper() + r.judgment[1:])} & {int(r.items)} & "
                     f"{int(r.agree)} & {r.raw_agreement:.3f} & {kappa} & {r.manuscript_agreement_weighted:.3f} & "
                     f"{ms_kappa} \\\\")
        last = r.task
    return lines + [r"\hline", r"\end{tabular}", r"\end{table}", ""]


def table_situations():
    """Table of all 32 prisoner's dilemma situations for GPT and DeepSeek under the baseline prompts.

    One row per situation (own last action, cooperating neighbors 0-8, best-scoring neighbor's last action).
    For each framing, the cached answer used in the archived (main-text) runs and the cooperation share in the
    50 fresh draws. Written to its own file, analysis/tables/si_spd_situations.tex, and to
    analysis/derived/robustness/situations_baseline.csv.
    """
    fresh_path = os.path.join(OUT, "conditions_by_situation.csv")
    cached_path = os.path.join(OUT, "probs_by_situation.csv")
    if not (os.path.exists(fresh_path) and os.path.exists(cached_path)):
        print("NOTE. situations table skipped, conditions_by_situation.csv or probs_by_situation.csv is absent")
        return
    fresh = pd.read_csv(fresh_path)
    fresh = fresh[fresh.folder.isin(["gpt_baseline", "deepseek_baseline"])].copy()
    cached = pd.read_csv(cached_path)
    key = ["model", "arm", "own", "coop_count", "best"]
    assert not fresh.duplicated(key).any(), "duplicate fresh situations"
    assert not cached.duplicated(key).any(), "duplicate cached situations"
    sit = sorted(set(zip(fresh.own, fresh.coop_count, fresh.best)), key=lambda t: (t[0] != COOP, t[1], t[2] != COOP))
    assert len(sit) == 32, f"expected 32 situations, found {len(sit)}"
    for m in ["GPT", "DeepSeek"]:
        for arm in ARMS:
            n = len(fresh[(fresh.model == m) & (fresh.arm == arm)])
            assert n == 32, f"{m} {arm}: {n} fresh situations, expected 32"
    f_idx = fresh.set_index(key)
    c_idx = cached.set_index(key)
    rows, lines = [], []
    abbr = {COOP: "C", DEF: "D"}
    for m in ["GPT", "DeepSeek"]:
        lines.append(r"\hline")
        lines.append(r"\multicolumn{10}{l}{\textit{" + m + r"}} \\")
        for own, k, best in sit:
            cells = []
            row = dict(model=m, own=own, coop_count=int(k), best=best, expected=best)
            for arm in ARMS:
                fr = f_idx.loc[(m, arm, own, k, best)]
                share = fr.coop_share
                c_act = c_idx.loc[(m, arm, own, k, best)].cached_action if (m, arm, own, k, best) in c_idx.index else None
                row[f"{arm}_cached"] = c_act
                row[f"{arm}_fresh"] = share
                row[f"{arm}_draws"] = int(fr.draws)
                row[f"{arm}_readable"] = int(fr.readable)
                cells.append(abbr[c_act] if isinstance(c_act, str) else "--")
                cells.append(f"{share:.2f}" if pd.notna(share) else "--")
            rows.append(row)
            lines.append(f"{abbr[own]} & {int(k)} & {abbr[best]} & {abbr[best]} & " + " & ".join(cells) + r" \\")
    save(pd.DataFrame(rows), "situations_baseline.csv")
    head = [r"\begin{footnotesize}", r"\begin{longtable}{cccc cc cc cc}",
            r"\caption{\textbf{Every prisoner's dilemma situation, with the cached and fresh answers.} Baseline prompts. "
            r"A situation is the agent's last action (\emph{Own}), its number of cooperating neighbors (\emph{$k$}) and "
            r"the last action of its best-scoring neighbor (\emph{Best}); C is cooperate and D is defect. "
            r"\emph{Expected} is the action of the classic imitate-best rule when the best-scoring neighbor outscores the "
            r"agent; when the agent outscores all its neighbors the rule keeps the agent's own action, which the situation "
            r"alone does not determine. \emph{Cached} is the single stored answer each situation received in the "
            r"main-text simulations, with a dash for a situation those runs never reached. \emph{Fresh} is the share of "
            r"cooperating answers among 50 draws without the cache, excluding unreadable draws. The DeepSeek draws come "
            r"from the model DeepSeek now serves under the archived name.}\label{tab:spd-situations}\\",
            r"\hline", r" & & & & \multicolumn{2}{c}{Calculator} & \multicolumn{2}{c}{Reasoner} & \multicolumn{2}{c}{Role-player} \\",
            r"Own & $k$ & Best & Expected & Cached & Fresh & Cached & Fresh & Cached & Fresh \\",
            r"\endfirsthead",
            r"\hline", r"Own & $k$ & Best & Expected & Cached & Fresh & Cached & Fresh & Cached & Fresh \\", r"\endhead",
            r"\hline", r"\endfoot"]
    text = "\n".join(head + lines + [r"\end{longtable}", r"\end{footnotesize}", ""])
    assert text.count("{") == text.count("}"), "unbalanced braces in si_spd_situations.tex"
    assert text.count(r"\begin{") == text.count(r"\end{")
    cap = re.search(r"\\caption\{.*", text).group(0)
    assert ":" not in re.sub(r"\\(label|ref)\{[^}]*\}", "", cap), "colon in the situations caption"
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, "si_spd_situations.tex"), "w") as f:
        f.write(text)
    print(f"wrote {os.path.relpath(os.path.join(TABLES, 'si_spd_situations.tex'), ROOT)}")


def part_tables():
    lines = []
    for letter, name, fn in [("a", "conditions_replay.csv", table_conditions), ("b", "probs_by_cell.csv", table_probs),
                             ("c", "rationale_contradictions.csv", table_rationales),
                             ("d", "coding_agreement.csv", table_agreement)]:
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            print(f"NOTE. table ({letter}) skipped, analysis/derived/robustness/{name} is absent")
            continue
        lines += fn(path)
    table_situations()  # its own file, analysis/tables/si_spd_situations.tex
    if not lines:
        print("NOTE. no table inputs, si_spd_robustness.tex not written")
        return
    text = "\n".join(lines)
    assert text.count("{") == text.count("}"), "unbalanced braces in si_spd_robustness.tex"
    assert text.count(r"\begin{") == text.count(r"\end{")
    for cap in re.findall(r"\\caption\{.*", text):
        assert ":" not in re.sub(r"\\(texttt|ref)\{[^}]*\}", "", cap), f"colon in a caption. {cap[:80]}"
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, "si_spd_robustness.tex"), "w") as f:
        f.write(text)
    print(f"wrote {os.path.relpath(os.path.join(TABLES, 'si_spd_robustness.tex'), ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["probs", "perm", "conditions", "rationales", "agreement", "tables"],
                    choices=["probs", "perm", "conditions", "rationales", "agreement", "tables"])
    ap.add_argument("--root", default="~/Dropbox/ABM/spd_robustness")
    ap.add_argument("--resample-root", default="~/Dropbox/ABM/sm_checks")
    a = ap.parse_args()
    root, resample_root = os.path.expanduser(a.root), os.path.expanduser(a.resample_root)
    global OUT, TABLES
    for folder in condition_folders(root):  # a dry run (mock provider) must not overwrite the repo's results
        with open(os.path.join(folder, "run_info.json")) as f:
            if json.load(f)["provider"] == "mock":
                OUT, TABLES = os.path.join(root, "analysis_mock/robustness"), os.path.join(root, "analysis_mock/tables")
                print(f"NOTE. {root} holds mock draws. All outputs of this run go to {os.path.join(root, 'analysis_mock')}, "
                      "not to analysis/derived/robustness or analysis/tables")
                break
    os.makedirs(OUT, exist_ok=True)
    for part in a.parts:
        print(f"== {part}", flush=True)
        {"probs": lambda: part_probs(resample_root), "perm": lambda: part_perm(resample_root),
         "conditions": lambda: part_conditions(root), "rationales": lambda: part_rationales(root),
         "agreement": part_agreement, "tables": part_tables}[part]()
    if NO_READABLE:
        sys.exit(f"FAILED. {len(NO_READABLE)} situation(s) had no readable draw, so their framings were left out "
                 f"of table (a). All other results were written. See {os.path.join(OUT, 'conditions_no_readable.csv')}")


if __name__ == "__main__":
    main()
