#!/usr/bin/env bash
# SPD robustness checks (Nov 2026). Fresh draws, no cache, over the full SPD state space
# (32 situations per framing), then the analysis in analysis/python/08_spd_robustness.py.
# Every condition is 50 draws per situation with --states all. The token cap is 4096 for GPT
# (as in the archived runs; GPT answers use about 150 tokens) and 8192 for DeepSeek and the
# OpenRouter models, whose reasoning can use up 4096 and return an empty answer.
#   GPT (no temperature sent, as in the archived runs) and DeepSeek at temperature 0, six variants each
#     baseline, rationale_first, label_swap (calculator only), goal, no_beliefs (reasoner and
#     role-player only), nowak_may
#   DeepSeek baseline at temperature 1                                (folder deepseek_baseline_t1)
#   Three more models through OpenRouter at temperature 1, baseline and nowak_may
# One folder per condition, $OUT/<model_label>_<variant>[_t1], each with items.csv, calls.csv,
# raw.jsonl, run_info.json (schema at the top of scripts/resample_states.py).
# The three provider streams run in parallel, each with its own log in $OUT.
# Usage, from the repo root:
#   export OPENAI_API_KEY=...  DEEPSEEK_API_KEY=...  OPENROUTER_API_KEY=...   # never commit these
#   DRY=1 bash scripts/run_spd_robustness.sh              # mock provider, 2 draws, no keys, no cost
#   caffeinate -is bash scripts/run_spd_robustness.sh
#   SKIP_OPENAI=1 / SKIP_DEEPSEEK=1 / SKIP_OPENROUTER=1   # leave a stream out (e.g. no key yet)
#   SKIP_ANALYSIS=1                                       # data collection only
#   CONFIRM=1                                             # start without the prompt after the cost estimate
# Rerunning resumes: finished calls are skipped, finished folders make no calls.
set -euo pipefail
cd "$(dirname "$0")/.."

GPT=gpt-5.4-mini-2026-03-17
DS=deepseek-v4-flash
# OpenRouter slugs, checked against https://openrouter.ai/api/v1/models on 2026-11-28.
OR_HAIKU=anthropic/claude-haiku-5.5       # Claude Haiku 5.5
OR_GEMINI=google/gemini-3.1-flash-lite    # Gemini 3.1 Flash-Lite
OR_QWEN=qwen/qwen3.8-27b                  # open weights: huggingface.co/Qwen/Qwen3.8-27B
D=50
OUT="${OUT:-$HOME/Dropbox/ABM/spd_robustness}"
RESAMPLE="${RESAMPLE:-$HOME/Dropbox/ABM/sm_checks}"   # gpt_pd, deepseek_drift_pd from run_sm_checks.sh. Set RESAMPLE=... if elsewhere

# Cost estimate inputs. USD per million tokens (input, output). GPT and DeepSeek are the list prices
# OpenRouter showed for the same models on 2026-11-28 and stand in for the direct APIs. OpenRouter
# prices are read from the live model list. Tokens per call come from the Nov 2026 fresh draws:
# GPT 268 in and 151 out, DeepSeek 302 in and 962 out (reasoning tokens included).
GPT_IN=0.75; GPT_OUT=4.50; DS_IN=0.09; DS_OUT=0.18
TOK_IN=300; GPT_TOK_OUT=160; OTHER_TOK_OUT=1000
CAP_GPT=4096; CAP_OTHER=8192   # output-token caps per call, also the worst case for the cost

P_OA=openai; P_DS=deepseek; P_OR=openrouter
SKIP_OPENAI="${SKIP_OPENAI:-0}"; SKIP_DEEPSEEK="${SKIP_DEEPSEEK:-0}"; SKIP_OPENROUTER="${SKIP_OPENROUTER:-0}"
DRY="${DRY:-0}"
if [[ "$DRY" == "1" ]]; then
  P_OA=mock; P_DS=mock; P_OR=mock; D=2; OUT="${OUT}_dryrun"
fi

# ---------------------------------------------------------------- preflight (before any paid call)
if [[ "$DRY" != "1" ]]; then
  [[ "$SKIP_OPENAI" == "1" ]] || : "${OPENAI_API_KEY:?set OPENAI_API_KEY first (or SKIP_OPENAI=1)}"
  [[ "$SKIP_DEEPSEEK" == "1" ]] || : "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY first (or SKIP_DEEPSEEK=1)}"
  [[ "$SKIP_OPENROUTER" == "1" ]] || : "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY first (or SKIP_OPENROUTER=1)}"
fi
if [[ "${SKIP_ANALYSIS:-0}" != "1" ]]; then
  [[ -f analysis/python/08_spd_robustness.py ]] || { echo "analysis/python/08_spd_robustness.py is missing (or SKIP_ANALYSIS=1)"; exit 1; }
fi
mkdir -p "$OUT"

# situations per variant: 96 with three framings, 32 for label_swap, 64 for no_beliefs
SIX=$(( (96 + 96 + 32 + 96 + 64 + 96) * D ))   # six variants of one model
CALLS_OA=0; CALLS_DS=0; CALLS_OR_EACH=0
[[ "$SKIP_OPENAI" == "1" ]] || CALLS_OA=$SIX
[[ "$SKIP_DEEPSEEK" == "1" ]] || CALLS_DS=$(( SIX + 96 * D ))
[[ "$SKIP_OPENROUTER" == "1" ]] || CALLS_OR_EACH=$(( 2 * 96 * D ))
echo "planned calls at $D draws per situation. GPT $CALLS_OA, DeepSeek $CALLS_DS, OpenRouter 3 x $CALLS_OR_EACH," \
     "total $(( CALLS_OA + CALLS_DS + 3 * CALLS_OR_EACH )) (already finished calls are skipped)"

if [[ "$DRY" == "1" ]]; then
  echo "DRY=1. Mock provider, no keys, no cost, output in $OUT"
else
  MODELS_JSON=""
  if [[ "$SKIP_OPENROUTER" != "1" ]]; then
    MODELS_JSON="$OUT/openrouter_models.json"
    curl -fsS --max-time 60 https://openrouter.ai/api/v1/models -o "$MODELS_JSON"
  fi
  python - "$MODELS_JSON" "$CALLS_OA" "$CALLS_DS" "$CALLS_OR_EACH" "$TOK_IN" "$GPT_TOK_OUT" "$OTHER_TOK_OUT" \
      "$GPT_IN" "$GPT_OUT" "$DS_IN" "$DS_OUT" "$OR_HAIKU" "$OR_GEMINI" "$OR_QWEN" "$CAP_GPT" "$CAP_OTHER" <<'PY'
import json
import sys
models_json = sys.argv[1]
calls_oa, calls_ds, calls_or, tok_in, gpt_tok_out, other_tok_out = map(int, sys.argv[2:8])
gpt_in, gpt_out, ds_in, ds_out = map(float, sys.argv[8:12])
slugs = sys.argv[12:15]
cap_gpt, cap_other = map(int, sys.argv[15:17])
total = 0.0
# worst case, every call uses the whole output cap
worst = calls_oa * (tok_in * gpt_in + cap_gpt * gpt_out) / 1e6 + calls_ds * (tok_in * ds_in + cap_other * ds_out) / 1e6
cost = calls_oa * (tok_in * gpt_in + gpt_tok_out * gpt_out) / 1e6
print(f"cost estimate GPT        ${cost:8.2f}  ({calls_oa} calls, {tok_in} in and {gpt_tok_out} out tokens per call)")
total += cost
cost = calls_ds * (tok_in * ds_in + other_tok_out * ds_out) / 1e6
print(f"cost estimate DeepSeek   ${cost:8.2f}  ({calls_ds} calls, {tok_in} in and {other_tok_out} out tokens per call)")
total += cost
if models_json:
    with open(models_json) as f:
        listed = {m["id"]: m for m in json.load(f)["data"]}
    assert len(listed) > 50, "OpenRouter model list looks incomplete"
    missing = [s for s in slugs if s not in listed]
    assert not missing, f"OpenRouter slug(s) not in the model list: {missing}. Fix the variables at the top of the runner."
    for s in slugs:
        p = listed[s]["pricing"]
        cost = calls_or * (tok_in * float(p["prompt"]) + other_tok_out * float(p["completion"]))
        worst += calls_or * (tok_in * float(p["prompt"]) + cap_other * float(p["completion"]))
        print(f"cost estimate {s}  ${cost:8.2f}  ({calls_or} calls, {tok_in} in and {other_tok_out} out tokens per call)")
        total += cost
        if "temperature" not in (listed[s].get("supported_parameters") or []):
            print(f"  note. {s} does not list temperature as a supported parameter, so OpenRouter may drop it")
print(f"cost estimate total      ${total:8.2f}  (output tokens of reasoning models are uncertain)")
print(f"worst case               ${worst:8.2f}  (every call uses its whole cap, {cap_gpt} tokens for GPT and {cap_other} for the others)")
PY
  if [[ "${CONFIRM:-0}" != "1" ]]; then
    read -r -p "Type yes to start the paid run, anything else stops it. " ANSWER || ANSWER=""
    [[ "$ANSWER" == "yes" ]] || { echo "stopped before any paid call"; exit 1; }
  fi
fi
{ echo "git commit: $(git rev-parse --short HEAD)"; echo "started: $(date)"; echo "draws: $D"; } | tee "$OUT/run_info.txt"

# ---------------------------------------------------------------- data collection
resample() {  # folder provider model panel_provider temperature variant [extra options]
  local folder=$1 provider=$2 model=$3 panel=$4 temperature=$5 variant=$6
  shift 6
  echo "=== $folder ($(date))"
  python scripts/resample_states.py --game pd --provider "$provider" --model "$model" \
    --panel-provider "$panel" --temperatures "$temperature" --states all --variant "$variant" \
    --draws "$D" --max-tokens "$CAP" --out "$OUT/$folder" "$@"
}

stream_openai() {  # GPT-5.x takes no temperature. The API default applies and 1 is recorded
  local CAP=$CAP_GPT
  resample gpt_baseline        "$P_OA" "$GPT" openai 1 baseline
  resample gpt_rationale_first "$P_OA" "$GPT" openai 1 rationale_first
  resample gpt_label_swap      "$P_OA" "$GPT" openai 1 label_swap --arms calculator
  resample gpt_goal            "$P_OA" "$GPT" openai 1 goal
  resample gpt_no_beliefs      "$P_OA" "$GPT" openai 1 no_beliefs --arms reasoner roleplayer
  resample gpt_nowak_may       "$P_OA" "$GPT" openai 1 nowak_may
}

stream_deepseek() {
  local CAP=$CAP_OTHER
  resample deepseek_baseline        "$P_DS" "$DS" deepseek 0 baseline
  resample deepseek_rationale_first "$P_DS" "$DS" deepseek 0 rationale_first
  resample deepseek_label_swap      "$P_DS" "$DS" deepseek 0 label_swap --arms calculator
  resample deepseek_goal            "$P_DS" "$DS" deepseek 0 goal
  resample deepseek_no_beliefs      "$P_DS" "$DS" deepseek 0 no_beliefs --arms reasoner roleplayer
  resample deepseek_nowak_may       "$P_DS" "$DS" deepseek 0 nowak_may
  resample deepseek_baseline_t1     "$P_DS" "$DS" deepseek 1 baseline
}

# No archived runs exist for these models. cached_action and n_cached_decisions in their items.csv are
# GPT's (panel_provider openai in run_info.json) and must not be read as these models' cached answers.
# Temperature 1 is requested. OpenRouter drops it for a model that does not list temperature as a
# supported parameter (the preflight prints a note for each such model; on 2026-11-28 that was Claude
# Haiku 5.5), while run_info.json still records 1.
stream_openrouter() {
  local CAP=$CAP_OTHER
  resample haiku_baseline   "$P_OR" "$OR_HAIKU"  openai 1 baseline
  resample haiku_nowak_may  "$P_OR" "$OR_HAIKU"  openai 1 nowak_may
  resample gemini_baseline  "$P_OR" "$OR_GEMINI" openai 1 baseline
  resample gemini_nowak_may "$P_OR" "$OR_GEMINI" openai 1 nowak_may
  resample qwen_baseline    "$P_OR" "$OR_QWEN"   openai 1 baseline
  resample qwen_nowak_may   "$P_OR" "$OR_QWEN"   openai 1 nowak_may
}

PID_OA=""; PID_DS=""; PID_OR=""
if [[ "$SKIP_OPENAI" != "1" ]]; then
  ( stream_openai ) > "$OUT/stream_openai.log" 2>&1 &
  PID_OA=$!
fi
if [[ "$SKIP_DEEPSEEK" != "1" ]]; then
  ( stream_deepseek ) > "$OUT/stream_deepseek.log" 2>&1 &
  PID_DS=$!
fi
if [[ "$SKIP_OPENROUTER" != "1" ]]; then
  ( stream_openrouter ) > "$OUT/stream_openrouter.log" 2>&1 &
  PID_OR=$!
fi
echo "streams running. Follow them with tail -f $OUT/stream_*.log"

FAILED=0
if [[ -n "$PID_OA" ]]; then
  if wait "$PID_OA"; then echo "openai stream finished"; else echo "openai stream FAILED, see $OUT/stream_openai.log"; FAILED=1; fi
fi
if [[ -n "$PID_DS" ]]; then
  if wait "$PID_DS"; then echo "deepseek stream finished"; else echo "deepseek stream FAILED, see $OUT/stream_deepseek.log"; FAILED=1; fi
fi
if [[ -n "$PID_OR" ]]; then
  if wait "$PID_OR"; then echo "openrouter stream finished"; else echo "openrouter stream FAILED, see $OUT/stream_openrouter.log"; FAILED=1; fi
fi
if [[ "$FAILED" != "0" ]]; then
  echo "at least one stream failed. Rerun the same command to resume. No analysis was run."
  exit 1
fi

# ---------------------------------------------------------------- analysis (no API)
if [[ "${SKIP_ANALYSIS:-0}" == "1" ]]; then
  echo "SKIP_ANALYSIS=1. Analysis not run"
else
  python analysis/python/08_spd_robustness.py --root "$OUT" --resample-root "$RESAMPLE" 2>&1 | tee "$OUT/analysis.log"
fi
echo "finished: $(date)" | tee -a "$OUT/run_info.txt"
