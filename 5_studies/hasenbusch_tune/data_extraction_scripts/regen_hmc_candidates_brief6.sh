#!/bin/bash
# Regenerate the brief of all six HMC candidates against the production baseline (B2_t24,
# D_10_40_80, D_8_16_32_64, B1D10, W170, W170L12). Cost is compared within one code: Chroma
# 20-trajectory chains from cfg_2000, seed 300, all with the multigrid/CG crossover rule except the
# production baseline (2 multigrid setups). The multistart test (5 trajectories from each of 9
# production starts) ran in Grid for the first three and in Chroma for the last three, so its table
# shows dH and acceptance only. Wilson flow on each candidate's 20-trajectory chain (Grid chains for
# the first three, Chroma chains for the last three), one flow program for all, against the
# production ensemble.
#
# This script IS the manifest: every run directory and flow log the brief rests on is listed below.
#
# Outputs (outdir default runs/2026_12_14_candidates_brief6, outside the git tree; a cache):
#   chains.csv, chains_summary.md, chains_per_accepted.md, chains_force_time.md
#   ms_chroma.csv, ms_table.md, flow_table.md, wflow_scales.md
#   figures: __docs/figs/<FIGPRE>_{summary,wflow_scales}.png
#   doc_check.txt   check_doc_tables.py: the brief against the outputs, once the brief names them
#
# Usage:  regen_hmc_candidates_brief6.sh [outdir]

set -euo pipefail
BASE=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
R=$BASE/runs
S=$BASE/grid-lqcd-workflow/5_studies/hasenbusch_tune/data_extraction_scripts
FIGS=$BASE/__docs/figs
FIGPRE=2026_12_14_brief6
OUT=${1:-$R/2026_12_14_candidates_brief6}
UV=/global/homes/v/vpa/.local/bin/uv
PY="$UV run --project $BASE/grid-lqcd-workflow python"
DOC=$BASE/__docs/2026_12_14_hmc_candidates_brief.md
mkdir -p "$OUT" "$FIGS"

# ---- Chroma 20-trajectory chains from cfg_2000 (run directories, in trajectory order) ----
CH1=$R/2026_10_8_chroma_baseg_mds12_mgall20_s300
CH2=$R/2026_10_26_chroma_baseg_mds12_base_20_s301
XO=$R/2026_11_26_chroma_baseg_mds12_at2A_baseline_s300
B2T24=$R/2026_11_26_chroma_baseg_mds12_at2A_B2t24_c300,$R/2026_11_27_chroma_baseg_mds12_at2A_B2t24_c300r1,$R/2026_12_1_chroma_baseg_mds12_at2X_B2t24_c300_to20
D10=$R/2026_12_2_chroma_baseg_mds10_at2X_D10_xo20_s300
D8=$R/2026_12_2_chroma_baseg_mds8_at2X_D8g64_xo20_s300
B1D10=$R/2026_11_27_chroma_baseg_mds10_at2A_B1D10_c300,$R/2026_12_1_chroma_baseg_mds10_at2X_B1D10_c300_to20
W170=$R/2026_12_5_chroma_baseg_mds10_at2A_W170_c300,$R/2026_12_8_chroma_baseg_mds10_at2X_W170_c300_to20
W170L12=$R/2026_12_5_chroma_baseg_mds12_at2A_W170L12_c300,$R/2026_12_8_chroma_baseg_mds12_at2X_W170L12_c300_to20,$R/2026_12_8_chroma_baseg_mds12_at2X_W170L12_c300_to20b
python3 "$S/chroma_runs_csv.py" \
  --run "baseline chain 1=$CH1" --run "baseline chain 2=$CH2" \
  --run "baseline ladder (crossover)=$XO" \
  --run "B2_t24=$B2T24" --run "D_10_40_80=$D10" --run "D_8_16_32_64=$D8" \
  --run "B1D10=$B1D10" --run "W170=$W170" --run "W170L12=$W170L12" \
  --csv "$OUT/chains.csv"
ORDER="production baseline,baseline ladder (crossover),B2_t24,D_10_40_80,D_8_16_32_64,B1D10,W170,W170L12"
python3 "$S/candidate_tables.py" "$OUT/chains.csv" --ref "production baseline" \
  --combine "production baseline=baseline chain 1+baseline chain 2" \
  --order "$ORDER" > "$OUT/chains_summary.md"
python3 "$S/per_accepted_table.py" "$OUT/chains.csv" --ref "production baseline" \
  --combine "production baseline=baseline chain 1+baseline chain 2" \
  --order "$ORDER" > "$OUT/chains_per_accepted.md"
python3 "$S/chroma_force_time.py" --run "production baseline=$CH1,$CH2" \
  --run "baseline ladder (crossover)=$XO" --run "B2_t24=$B2T24" --run "D_10_40_80=$D10" \
  --run "D_8_16_32_64=$D8" --run "B1D10=$B1D10" --run "W170=$W170" --run "W170L12=$W170L12" \
  > "$OUT/chains_force_time.md"

# ---- the 9 production starts: Chroma arms (this campaign's) and Grid arms (multistart-validation) ----
STARTS="djm3_1000,djm1_1800,djm2_700,djm1_2600,djm2_1400,djm1_1000,djm2_2100,djm3_2700,djm3_3300"
GRID_MS=$R/2026_11_13_multistart_analysis/ms.csv
MS_ARGS=()
for arm in B1D10 W170 W170L12; do
  for start in ${STARTS//,/ }; do
    d=$(ls -d "$R"/2026_12_*_chroma_baseg_mds1[02]_ms50?_"${arm}_${start}" 2>/dev/null | tail -1 || true)
    [ -n "$d" ] && grep -q "<deltaH>" "$d"/*.xmldat || continue
    MS_ARGS+=(--run "${arm}_${start}=$d")
  done
done
python3 "$S/chroma_runs_csv.py" "${MS_ARGS[@]}" --csv "$OUT/ms_chroma.csv"
python3 "$S/chroma_multistart_table.py" "$OUT/ms_chroma.csv" --arms "B1D10,W170,W170L12" \
  --starts "$STARTS" --grid-csv "$GRID_MS" --grid-arms "baseline,B2_t24,D_10_40_80,D_8_16_32_64" \
  --no-time > "$OUT/ms_table.md"

# ---- summary figure ----
$PY "$S/plot_candidates_summary.py" "$OUT/chains.csv" "$FIGS/${FIGPRE}_summary.png" \
  --ref "production baseline=baseline chain 1+baseline chain 2" \
  --arms "production baseline,baseline ladder (crossover),B2_t24,D_10_40_80,D_8_16_32_64,B1D10,W170,W170L12" \
  --display "production baseline=production baseline (12/12/48/48);baseline ladder (crossover)=baseline ladder + crossover rule;B2_t24=B2_t24 (12/12/24/48);D_10_40_80=D_10_40_80 (10/10/40/80);D_8_16_32_64=D_8_16_32_64 (8/16/32/64);B1D10=B1D10 (10/10/40/80);W170=W170 (10/10/40/80);W170L12=W170L12 (12/12/24/48)" \
  --ms "Grid=$GRID_MS" --ms "Chroma=$OUT/ms_chroma.csv" \
  --ms-arm "production baseline=Grid:baseline" --ms-arm "B2_t24=Grid" --ms-arm "D_10_40_80=Grid" \
  --ms-arm "D_8_16_32_64=Grid" --ms-arm "B1D10=Chroma" --ms-arm "W170=Chroma" --ms-arm "W170L12=Chroma" \
  --title "48³×96: cost and ΔH spread of the HMC candidates against the production baseline (cost: Chroma)"

# ---- Wilson flow: Grid chains (baseline and the first three), Chroma chains (the last three) ----
FLOW=("$R"/2026_10_28_wflow_tune1_set/flow_[0-3].log "$R"/2026_11_16_wflow_bench_base_b2t24/flow_*.log
      "$R"/*_wflow_t2fin_seg[12]/flow_*.log "$R"/*_wflow_bench_d10/flow_*.log "$R"/2026_12_10_wflow_at2/flow_*.log)
FLOW_PROD=("$R"/2026_10_28_wflow_production_set/flow_[0-3].log "$R/2026_10_26_wflow_validate_cheap_t42/test.log")
python3 "$S/chain_flow_table.py" \
  --chain "2026_10_7_baseG_trajl1_seed300_20/=baseline (Grid chain)" \
  --chain "_B2_tail24_s30=B2_t24 (Grid chain)" \
  --chain "_D_10_40_80_s300=D_10_40_80 (Grid chain)" \
  --chain "_t2fin_8_16_32_128_s300=D_8_16_32_64 (Grid chain, gauge 128)" \
  --chain "at2A_B1D10_c300/=B1D10 (Chroma chain)" --chain "at2A_W170_c300/=W170 (Chroma chain)" \
  --chain "at2A_W170L12_c300/=W170L12 (Chroma chain)" \
  --prod "2.739,0.022,1.914,0.013" --ref "baseline (Grid chain),2.7415,0.0038,1.9186,0.0021" \
  "${FLOW[@]}" > "$OUT/flow_table.md"
$PY "$S/plot_wflow_scales.py" "$FIGS/${FIGPRE}_wflow_scales.png" \
  --rows "Grid baseline,Grid B2_t24,Grid D_10_40_80,Grid D_8_16_32_64,Chroma B1D10,Chroma W170,Chroma W170L12" \
  --title "Wilson-flow scales of the candidates' 20-trajectory chains against the production ensemble" \
  "${FLOW[@]}" "${FLOW_PROD[@]}" > "$OUT/wflow_scales.md"

# ---- the brief against these outputs, once it names them ----
if [ -f "$DOC" ] && grep -q "check_doc_tables" "$DOC"; then
  python3 "$S/check_doc_tables.py" "$DOC" "2=$OUT/chains_summary.md" "2=$OUT/chains_per_accepted.md" \
    "3=$OUT/ms_table.md" "4=$OUT/flow_table.md" "5=$OUT/chains_force_time.md" | tee "$OUT/doc_check.txt"
fi
echo "outputs in $OUT and $FIGS/${FIGPRE}_*"
