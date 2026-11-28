#!/usr/bin/env bash
# Supplementary-Materials checks on cached responses (Nov 2026). Fresh draws, no cache, then the
# no-API analysis. Outputs go to $OUT; the analysis writes analysis/derived/caching/*.csv.
#   gpt_pd             GPT-5.4-mini, every prisoner's-dilemma situation, 100 draws   (~7,400 calls)
#   deepseek_drift_pd  DeepSeek's current model (deepseek-v4-flash now routes to V4.1-Flash) at
#                      temperature 0, every situation, 10 draws, vs the cached V4 answers (~590 calls)
#   gpt_cv             GPT-5.4-mini, civil violence calculator, 25 archived prompts per 0.05
#                      net-incentive bin, 10 draws each                                 (~6,000 calls)
#   analysis           analysis/python/07_caching_checks.py (reuse shares, distinct rationale texts,
#                      exact replay and flips, perturbation, threshold-0 benchmark, resample summaries)
# Usage, from the repo root:
#   export OPENAI_API_KEY=...  DEEPSEEK_API_KEY=...     # never commit these
#   DRY=1 bash scripts/run_sm_checks.sh                 # mock provider: no keys, no cost
#   caffeinate -is bash scripts/run_sm_checks.sh
#   SKIP_DEEPSEEK=1 bash scripts/run_sm_checks.sh       # without a DeepSeek key
# Rerunning resumes any API part that stopped early.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${OUT:-$HOME/Dropbox/ABM/sm_checks}"
RAW="${RAW:-$HOME/Dropbox/ABM/five_simulation/PD_CV_outputs}"
GPT=gpt-5.4-mini-2026-03-17
OA=openai; DS=deepseek; D_PD=100; D_DS=10; D_CV=10
if [[ "${DRY:-0}" == "1" ]]; then
  OA=mock; DS=mock; D_PD=2; D_DS=2; D_CV=2; OUT="${OUT}_dryrun"
else
  : "${OPENAI_API_KEY:?set OPENAI_API_KEY first}"
  [[ "${SKIP_DEEPSEEK:-0}" == "1" ]] || : "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY first (or SKIP_DEEPSEEK=1)}"
fi
mkdir -p "$OUT"
{ echo "git commit: $(git rev-parse --short HEAD)"; echo "started: $(date)"; } | tee "$OUT/run_info.txt"

python scripts/resample_states.py --game pd --provider "$OA" --model "$GPT" \
  --draws "$D_PD" --out "$OUT/gpt_pd" 2>&1 | tee "$OUT/gpt_pd.log"

if [[ "${SKIP_DEEPSEEK:-0}" != "1" ]]; then
  python scripts/resample_states.py --game pd --provider "$DS" --model deepseek-v4-flash \
    --panel-provider deepseek --temperatures 0 --draws "$D_DS" --out "$OUT/deepseek_drift_pd" \
    2>&1 | tee "$OUT/deepseek_drift_pd.log"
fi

python scripts/resample_states.py --game cv --provider "$OA" --model "$GPT" --raw-root "$RAW" \
  --per-bin 25 --draws "$D_CV" --out "$OUT/gpt_cv" 2>&1 | tee "$OUT/gpt_cv.log"

python analysis/python/07_caching_checks.py --raw-root "$RAW" --resample-root "$OUT" 2>&1 | tee "$OUT/analysis.log"
echo "finished: $(date)" | tee -a "$OUT/run_info.txt"
