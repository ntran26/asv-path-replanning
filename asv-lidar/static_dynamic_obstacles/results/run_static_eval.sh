#!/usr/bin/env bash
# Thesis plan section 5 item 1 ("Run 1"): static evaluation by panel count.
# Evaluation only (baseline-v3 unchanged), safety off.
# v1.1 (2026-12-10): channels redrawn by the Paper 3 test set's width rule (7.5-10 m);
# the basin cells are v1.0's (regenerated and checked identical) and keep their runs,
# so only the channel stratum is evaluated.  v1.0's channel results are in
# results/static_eval/superseded_narrow_channels/.
cd "$(dirname "$0")/.."
LOG=results/static_eval/run.log
mkdir -p results/static_eval
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
note "== static evaluation set v1.1: build"
python src/baseline_config.py --check --config configs/baseline_v3.json 2>&1 | tail -1 | tee -a "$LOG"
python tools/tiers/static_eval.py --build >> "$LOG" 2>&1 || { note "build FAILED"; exit 1; }
note "   build done"
python tools/tiers/static_eval.py --model runs/sac_formulation_seed0_bl3/kept_best_3M/best_model.zip \
  --tag sacs0_bl3 --stratum channel >> "$LOG" 2>&1; note "   sacs0_bl3 (channel) exit $?"
python tools/tiers/static_eval.py --policy los_dwa --tag los_dwa_v2 --stratum channel >> "$LOG" 2>&1; note "   los_dwa_v2 (channel) exit $?"
python tools/tiers/static_eval.py --policy encounter_vo --tag encounter_vo_v2 --stratum channel >> "$LOG" 2>&1; note "   encounter_vo_v2 (channel) exit $?"
python tools/tiers/static_eval.py --report >> "$LOG" 2>&1; note "   report exit $?"
note "== static evaluation done"
