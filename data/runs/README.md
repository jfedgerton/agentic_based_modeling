# Analysis-ready run outputs

Per-run files for every simulation in the paper (107 run folders, 89 distinct runs; replays and excluded runs are
flagged by `analysis/R/01_run_index.R`, not removed here). Each run folder holds `config.json`, `summary.json`,
`time_series.csv`, and where the run produced them, `dyads.parquet` (crisis game) and `agent_panel.parquet`.

The folder layout mirrors the original batches (`one_simulation/`, `five_simulation/`, `second_step/`), so the R
pipeline runs against it directly. The figures built from the agents' coded reasons (Figs. 4 and 5B) also need the
coded-rationale tables in `data/derived_text/`, which were produced from the raw transcripts:

    mkdir -p analysis/derived/text && cp -r data/derived_text/* analysis/derived/text/
    ABM_ROOT=$(pwd)/data/runs PIPELINE_ROOT=$(pwd)/analysis Rscript analysis/R/run_all.R

Raw model transcripts (`llm_interactions.jsonl`, about 23 GB) and full decision logs (`records.jsonl`, `run.log`) are
not stored here because of their size; they are archived on Zenodo (https://doi.org/10.5281/zenodo.24692291).

The classic crisis-game runs with bluffing on (`ic_classic_seed42_76348bc0`, `ic_classic_seed42_851e2d79`) contain the
rerun with the corrected proposer demand rule, p_self + E[k] (commit 52033d1). The original runs, produced with
1 - p_self + E[k], are kept outside the repository.

The GPT crisis-game runs are the seed-42 rerun (`ic_calculator_seed42_9cec5ebb`, commit fa4c5a8;
`ic_reasoner_seed42_e5ea61e2` and `ic_roleplayer_seed42_ed3d1e27`, commit b970504). The earlier GPT crisis runs
(seeds 32, 52 and 62) are superseded and not used in the paper; their full outputs are in `superseded_runs.tar.gz` on
Zenodo, and copies of the original runs remain under `one_simulation/outputs/`, which the pipeline does not read.
`data/derived_text/ic_signal_labels_archived_runs.csv.gz` holds the coded reasons from those earlier runs, kept only
because the crisis-game hand-coding validation sample was drawn from them (see `analysis/run_all.sh`).
