#!/usr/bin/env bash
# GPT-only resample of the prisoner's-dilemma situations (Nov 2026, for the SM caching subsection).
# The archived runs cached one GPT response per distinct prompt and reused it for every agent, step
# and seed. This asks GPT-5.4-mini again, 100 times per situation, with no cache, using the same
# prompt builder, parser and request parameters as the simulation (default temperature; GPT-5.x
# accepts no temperature setting). The dated snapshot is pinned and the model id the API reports is
# saved with every call.
#   74 situations (calculator 26, role-player 28, reasoner 20) x 100 draws = 7,400 calls.
#
# Usage, from the repo root:
#   export OPENAI_API_KEY=...                  # never commit this
#   DRY=1 bash scripts/resample_gpt_pd.sh      # mock test: no key, no cost, seconds
#   caffeinate -is bash scripts/resample_gpt_pd.sh
# Rerunning the same command resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-$HOME/Dropbox/ABM/gpt_pd_resample_2026-11}"
MODEL="${MODEL:-gpt-5.4-mini-2026-03-17}"
PROVIDER=openai; DRAWS=100
if [[ "${DRY:-0}" == "1" ]]; then
  PROVIDER=mock; DRAWS=2; OUT="${OUT}_dryrun"
else
  : "${OPENAI_API_KEY:?set OPENAI_API_KEY first}"
fi
mkdir -p "$OUT"
{ echo "git commit: $(git rev-parse --short HEAD)"; echo "model requested: $MODEL"; echo "started: $(date)"; } | tee "$OUT/run_info.txt"

python scripts/resample_pd_states.py --provider "$PROVIDER" --model "$MODEL" --panel-provider openai \
  --temperatures 1.0 --draws "$DRAWS" --workers 16 \
  --runs-root data/runs/five_simulation/PD_CV_outputs --out "$OUT" 2>&1 | tee "$OUT/resample.log"

echo "finished: $(date)" | tee -a "$OUT/run_info.txt"
