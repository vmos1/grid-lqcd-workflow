#!/bin/bash
# Regenerate the benchmark of the three autotune 2 candidates (W170L12, W170, B1D10) against the
# production baseline, Chroma throughout, with the multigrid/CG crossover rule:
#   - 20-trajectory chains from cfg_2000 (seed 300), and the production baseline's two chains
#     (2 multigrid setups, the reference) and the baseline ladder with the crossover rule;
#   - 5 trajectories from each of 9 production starts (chroma_multistart_submit.sh), with Grid's
#     multistart arms on the same starts beside them as a yardstick (not paired);
#   - force per piece and time per piece from the Chroma logs;
#   - Wilson flow on the chains' configurations, against the production ensemble and the Grid
#     baseline chain.
#
# This script IS the manifest: every run directory and flow log the doc rests on is listed below.
# To add a run: its directory in the matching list, its label in the matching order.
#
# Outputs (outdir default runs/<date of first use>_at2_benchmark, outside the git tree; a cache):
#   chroma.csv, chroma_summary.md, chroma_per_accepted.md     the chains from cfg_2000
#   chain_force_time.md, chain_force_peaks.md                 time and force per piece, chains
#   ms.csv, ms_force.csv, ms_tables.md, ms_force_peaks.md      the 9 starts
#   flow_table.md, wflow_scales.md                             Wilson flow
#   figures: __docs/figs/<FIGPRE>_{chroma_2x2,multistart,wflow_scales}.png
#   doc_check.txt   check_doc_tables.py: the doc against the outputs, once the doc names them
#
# Usage:  regen_autotune2_benchmark.sh [outdir]

set -euo pipefail
BASE=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
R=$BASE/runs
S=$BASE/grid-lqcd-workflow/5_studies/hasenbusch_tune/data_extraction_scripts
FIGS=$BASE/__docs/figs
FIGPRE=2026_12_11_at2bench
OUT=${1:-$R/2026_12_11_at2_benchmark}
UV=/global/homes/v/vpa/.local/bin/uv
PY="$UV run --project $BASE/grid-lqcd-workflow python"
DOC=$BASE/__docs/2026_12_11_autotune2_candidates_benchmark.md
mkdir -p "$OUT" "$FIGS"

# ---- the chains from cfg_2000 (run directories, in trajectory order) ----
CH1=$R/2026_10_8_chroma_baseg_mds12_mgall20_s300
CH2=$R/2026_10_26_chroma_baseg_mds12_base_20_s301
XO=$R/2026_11_26_chroma_baseg_mds12_at2A_baseline_s300
B1D10=$R/2026_11_27_chroma_baseg_mds10_at2A_B1D10_c300,$R/2026_12_1_chroma_baseg_mds10_at2X_B1D10_c300_to20
B1D10_301=$R/2026_11_27_chroma_baseg_mds10_at2A_B1D10_c301,$R/2026_11_27_chroma_baseg_mds10_at2A_B1D10_c301r1
W170=$R/2026_12_5_chroma_baseg_mds10_at2A_W170_c300,$R/2026_12_8_chroma_baseg_mds10_at2X_W170_c300_to20
W170L12=$R/2026_12_5_chroma_baseg_mds12_at2A_W170L12_c300,$R/2026_12_8_chroma_baseg_mds12_at2X_W170L12_c300_to20,$R/2026_12_8_chroma_baseg_mds12_at2X_W170L12_c300_to20b
python3 "$S/chroma_runs_csv.py" \
  --run "baseline chain 1=$CH1" --run "baseline chain 2=$CH2" \
  --run "baseline ladder (crossover)=$XO" \
  --run "B1D10=$B1D10" --run "B1D10 seed 301=$B1D10_301" \
  --run "W170=$W170" --run "W170L12=$W170L12" \
  --csv "$OUT/chroma.csv"
CH_ORDER="production baseline,baseline ladder (crossover),B1D10,B1D10 seed 301,W170,W170L12"
python3 "$S/candidate_tables.py" "$OUT/chroma.csv" --ref "production baseline" \
  --combine "production baseline=baseline chain 1+baseline chain 2" \
  --order "$CH_ORDER" > "$OUT/chroma_summary.md"
python3 "$S/per_accepted_table.py" "$OUT/chroma.csv" --ref "production baseline" \
  --combine "production baseline=baseline chain 1+baseline chain 2" \
  --order "$CH_ORDER" > "$OUT/chroma_per_accepted.md"
python3 "$S/chroma_force_time.py" --run "production baseline=$CH1,$CH2" \
  --run "baseline ladder (crossover)=$XO" --run "B1D10=$B1D10" --run "W170=$W170" \
  --run "W170L12=$W170L12" > "$OUT/chain_force_time.md"
python3 "$S/chroma_force_peaks.py" --run "production baseline=$CH1,$CH2" \
  --run "baseline ladder (crossover)=$XO" --run "B1D10=$B1D10" --run "W170=$W170" \
  --run "W170L12=$W170L12" --csv "$OUT/chain_force.csv" > "$OUT/chain_force_peaks.md"

# ---- figure of the chains: chain 1 shares seed 300 with the candidates ----
PBAND="0.5434195,0.0000297,production: mean ± 1 sd (9 configurations)"
python3 - "$OUT/chroma.csv" "$OUT/chroma_plot.csv" <<'EOF'
import csv, sys
order = ["baseline chain 1", "baseline ladder (crossover)", "B1D10", "W170", "W170L12"]
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["run"] in order]
rows.sort(key=lambda r: order.index(r["run"]))
w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
EOF
$PY "$S/plot_candidates_2x2.py" "$OUT/chroma_plot.csv" "$FIGS/${FIGPRE}_chroma_2x2.png" \
  --order "baseline chain 1,baseline ladder (crossover),B1D10,W170,W170L12" --named-colors \
  --display "baseline chain 1=production baseline, chain 1 (2 MG setups, 12/12/48/48);baseline ladder (crossover)=baseline ladder, crossover rule (10 traj);B1D10=B1D10 (tail −0.0300, 10/10/40/80);W170=W170 (−0.1700 / +0.1000, 10/10/40/80);W170L12=W170L12 (−0.1700 / +0.1000, 12/12/24/48)" \
  --band "$PBAND" \
  --title "Chroma, 48³×96: production baseline and the autotune 2 candidates from cfg_2000, seed 300 (τ0 1.414)"

# ---- the 9 production starts ----
ARMS="W170L12,W170,B1D10"
STARTS="djm3_1000,djm1_1800,djm2_700,djm1_2600,djm2_1400,djm1_1000,djm2_2100,djm3_2700,djm3_3300"
MS_ARGS=()
for arm in ${ARMS//,/ }; do
  for start in ${STARTS//,/ }; do
    d=$(ls -d "$R"/2026_12_*_chroma_baseg_mds1[02]_ms50?_"${arm}_${start}" 2>/dev/null | tail -1 || true)
    [ -n "$d" ] && grep -q "<deltaH>" "$d"/*.xmldat || continue
    MS_ARGS+=(--run "${arm}_${start}=$d")
  done
done
python3 "$S/chroma_runs_csv.py" "${MS_ARGS[@]}" --csv "$OUT/ms.csv"
python3 "$S/chroma_multistart_table.py" "$OUT/ms.csv" --arms "$ARMS" --starts "$STARTS" \
  --grid-csv "$R/2026_11_13_multistart_analysis/ms.csv" --grid-arms "baseline,B2_t24,D_10_40_80,D_8_16_32_64" \
  --subset "first pass, 4 starts=djm3_1000,djm1_1800,djm2_700,djm1_2600" \
  --subset "second pass, 5 starts=djm2_1400,djm1_1000,djm2_2100,djm3_2700,djm3_3300" > "$OUT/ms_tables.md"
python3 "$S/chroma_force_peaks.py" "${MS_ARGS[@]}" --csv "$OUT/ms_force.csv" > "$OUT/ms_force_peaks.md"
$PY "$S/plot_multistart_spikes.py" "$OUT/ms.csv" "$OUT/ms_force.csv" "$FIGS/${FIGPRE}_multistart.png" \
  --arms "$ARMS" --starts "$STARTS" \
  --style "W170L12=#009E73:^;W170=#CC79A7:D;B1D10=#E69F00:s" \
  --display "W170L12=W170L12 (light 12);W170=W170 (light 10);B1D10=B1D10 (light 10)" \
  --force-ref "0.30,cfg_2000 mean" \
  --title "Chroma, 48³×96: 5 trajectories from each of 9 production configurations, same seed per start in every arm"

# ---- Wilson flow ----
FLOW_NEW=("$R"/2026_12_10_wflow_at2/flow_*.log)
FLOW_GRID=("$R"/2026_10_28_wflow_tune1_set/flow_[0-3].log "$R"/2026_11_16_wflow_bench_base_b2t24/flow_*.log)
FLOW_PROD=("$R"/2026_10_28_wflow_production_set/flow_[0-3].log "$R/2026_10_26_wflow_validate_cheap_t42/test.log")
python3 "$S/chain_flow_table.py" \
  --chain "2026_10_7_baseG_trajl1_seed300_20/=Grid baseline" \
  --chain "at2A_baseline_s300/=baseline ladder (crossover)" \
  --chain "at2A_B1D10_c300/=B1D10" --chain "at2A_W170_c300/=W170" --chain "at2A_W170L12_c300/=W170L12" \
  --prod "2.739,0.022,1.914,0.013" --ref "Grid baseline,2.7415,0.0038,1.9186,0.0021" \
  --recorded "$OUT/chroma.csv" "${FLOW_NEW[@]}" "${FLOW_GRID[@]}" > "$OUT/flow_table.md"
$PY "$S/plot_wflow_scales.py" "$FIGS/${FIGPRE}_wflow_scales.png" \
  --rows "Grid baseline,Chroma baseline (crossover),Chroma B1D10,Chroma W170,Chroma W170L12" \
  --title "Wilson-flow scales: Chroma chains from cfg_2000 and the Grid baseline chain against the production ensemble" \
  "${FLOW_NEW[@]}" "${FLOW_GRID[@]}" "${FLOW_PROD[@]}" > "$OUT/wflow_scales.md"

# ---- the doc against these outputs, once it names them ----
if [ -f "$DOC" ] && grep -q "check_doc_tables" "$DOC"; then
  python3 "$S/check_doc_tables.py" "$DOC" "3=$OUT/chroma_summary.md" "3=$OUT/chroma_per_accepted.md" \
    "4=$OUT/ms_tables.md" "5=$OUT/chain_force_peaks.md" "6=$OUT/chain_force_time.md" \
    "7=$OUT/flow_table.md" | tee "$OUT/doc_check.txt"
fi
echo "outputs in $OUT and $FIGS/${FIGPRE}_*"
