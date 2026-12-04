#!/bin/bash
# =============================================================================================
# qphix_clov_summary.sh RUN_DIR -- summary of a qphix_clov_bench_lq3_job.sh run directory.
# Runs anywhere (login node included): reads RUN_DIR/manifest.tsv and each run's log, prints the
# table and writes RUN_DIR/summary.txt and RUN_DIR/summary.csv. The benchmark job calls it at its end.
#
# What is parsed from QPhiX's tests/time_clov_noqdp output (tests/timeClovNoQDP.cc):
#   section "Timing on cb=C isign=S"  clover Dslash chi = A^-1 D psi on one checkerboard,
#                                     1824 flop per checkerboard site; 2 isign x 2 cb x 3 repeats = 12
#   section "Timing M: isign=S"       even-odd preconditioned clover operator M = A - D A^-1 D (one
#                                     checkerboard), 3696 flop per checkerboard site; 2 isign x 3 = 6
#   lines   "<t> usec/iteration"      time per call, averaged over ranks
#           "Performance: <g> GFLOPS total"   whole job = one node here
#   QPhiX's next line, "GFLOPS / node", divides by the number of MPI RANKS (QMP "nodes"), not by
#   physical nodes: it is never used here.
#   "CG GFLOPS=" / "BICGSTAB GFLOPS=" with "Solver args_.iters=" before them (5 solves each), if run.
# Per case: best = highest GFLOPS of the repeats (the convention of Grid's Benchmark_usqcd summary),
# median over all repeats, and the time per call of the best and the median repeat.
# =============================================================================================
set -uo pipefail
RUN_DIR=${1:?usage: qphix_clov_summary.sh RUN_DIR}
MANIFEST=$RUN_DIR/manifest.tsv
[ -r "$MANIFEST" ] || { echo "ERROR: no $MANIFEST" >&2; exit 1; }

TXT=$RUN_DIR/summary.txt
CSV=$RUN_DIR/summary.csv
[ -w "$RUN_DIR" ] || { TXT=/dev/null; CSV=/dev/null; echo "(read-only $RUN_DIR: printing only)" >&2; }
# Which program ran (labels only; the parsing is the same): the Wilson one if any run log names it
# (qphix_clov_bench_lq3_job.sh PROGRAM=wilson, 2026-12-04).
WILSON=0
grep -q -s -F time_dslash_noqdp "$RUN_DIR"/*.log && WILSON=1

awk -v rundir="$RUN_DIR" -v csv="$CSV" -v wilson="$WILSON" '
function sortn(a, n,    i, j, t) {
  for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j + 1] = a[j]; a[j + 1] = t }
}
function med(a, n) { if (n == 0) return -1; sortn(a, n); return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2 }
function fmt(v, p) { return (v < 0) ? "-" : sprintf("%." p "f", v) }
# One output line per case of a timing row. g[], u[]: GFLOPS and usec samples (copies, sorted here).
function emit(cs, g, ng, u, nu, expect,    best, gmed, ubest, umed, st, key, lay) {
  if (ng == 0) return
  sortn(g, ng); sortn(u, nu)
  best = (ng > 0) ? g[ng] : -1
  gmed = med(g, ng)
  ubest = (nu > 0) ? u[1] : -1
  umed = med(u, nu)
  st = status
  if (st == "ok" && ng != expect) st = "partial"
  lay = R "x" T (dist != "" ? "@" dist : "")
  printf "%-3s %-8s %-4s %-2s %-12s %-10s %-8s %-12s %9s %9s %10s %10s %3d %s\n", \
    idx, cs, prec, S, dims, lay, geom, loc, fmt(best, 1), fmt(gmed, 1), fmt(ubest, 1), fmt(umed, 1), ng, st
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%s,%s\n", \
    idx, cs, prec, S, vol, dims, R, T, dist, geom, loc, by, bz, pxy, mc, iters, \
    fmt(best, 2), fmt(gmed, 2), fmt(ubest, 2), ng, st, logf > csv
  if (best > 0 && (st == "ok" || st == "partial")) {
    key = cs SUBSEP prec SUBSEP dims
    if (!(key in bestgf) || best > bestgf[key]) {
      bestgf[key] = best; bestus[key] = ubest; bestlay[key] = lay " geom " geom " S=" S " local " loc
      bestorder[key] = ++nbest
    }
    if (R == 64 && T == 1 && geom == "2.4.4.2" && dims == "48x48x48x16")
      prod[++nprod] = sprintf("%-8s %-4s S=%-2s %-10s %s GF/node best, %s median, %s us/call", cs, prec, S, lay, fmt(best, 1), fmt(gmed, 1), fmt(ubest, 1))
    if (R == 8 && T == 8 && geom == "1.2.2.2")
      grid[++ngrid] = sprintf("%-8s %-4s S=%-2s %-12s local %-12s %-10s %s GF/node best, %s median, %s us/call", cs, prec, S, dims, loc, lay, fmt(best, 1), fmt(gmed, 1), fmt(ubest, 1))
  }
}
BEGIN {
  FS = "\t"
  printf "idx,case,prec,soalen,volume,dims_per_node,ranks,threads,dist,geom,local,by,bz,pxy,minct,iters,gflops_node_best,gflops_node_median,usec_per_call_best,n,status,log\n" > csv
  if (wilson == 1) {
    printf "QPhiX Wilson benchmarks (tests/time_dslash_noqdp), run dir %s\n", rundir
    printf "GF/node: QPhiX \"GFLOPS total\" on one node. dslash = Wilson D (1320 flop/cb-site), mmat = even-odd Wilson M (2712 flop/cb-site).\n"
  } else {
    printf "QPhiX clover benchmarks (tests/time_clov_noqdp), run dir %s\n", rundir
    printf "GF/node: QPhiX \"GFLOPS total\" on one node. dslash = A^-1 D (1824 flop/cb-site), mmat = A - D A^-1 D (3696 flop/cb-site).\n"
  }
  printf "us/call: one application on one checkerboard (QPhiX \"usec/iteration\"). best = max over repeats.\n\n"
  printf "%-3s %-8s %-4s %-2s %-12s %-10s %-8s %-12s %9s %9s %10s %10s %3s %s\n", \
    "#", "case", "prec", "S", "vol/node", "layout", "geom", "local/rank", "GF best", "GF med", "us best", "us med", "n", "status"
}
/^#/ { next }
{
  idx = $1; type = $2; name = $3; vol = $4; dims = $5; prec = $6; S = $7; R = $8; T = $9; dist = $10
  geom = $11; loc = $12; by = $13; bz = $14; pxy = $15; mc = $16; iters = $17; status = $18; rc = $19
  secs = $20; logf = $21; note = $22
  if (type == "check") { checks[++nchk] = sprintf("%-6s %-4s S=%-2s %-14s geom %-8s lattice %-12s %s", status, prec, S, R "x" T (dist != "" ? "@" dist : ""), geom, dims, note); next }
  if (status == "SKIP") { skips[++nskip] = sprintf("%s %s: %s", idx, name, note); next }
  delete dg; delete du; delete mg; delete mu; delete cgg; delete cgi; delete bgg; delete bgi
  ndg = ndu = nmg = nmu = ncg = nbg = 0; sec = ""; lastit = -1
  path = rundir "/" logf
  while ((getline line < path) > 0) {
    if (line ~ /Timing on cb=/) { sec = "d"; continue }
    if (line ~ /Timing M: isign=/) { sec = "m"; continue }
    n = split(line, w, /[ \t]+/)
    if (line ~ /usec\/iteration/) {
      for (i = 1; i < n; i++) if (w[i + 1] == "usec/iteration") v = w[i] + 0
      if (sec == "d") du[++ndu] = v; else if (sec == "m") mu[++nmu] = v
    } else if (line ~ /Performance: .*GFLOPS total/) {
      for (i = 1; i < n; i++) if (w[i] == "Performance:") v = w[i + 1] + 0
      if (sec == "d") dg[++ndg] = v; else if (sec == "m") mg[++nmg] = v
    } else if (line ~ /^Solver args_\.iters=/) {
      sub(/^Solver args_\.iters=/, "", line); lastit = line + 0
    } else if (line ~ /^CG GFLOPS=/) {
      sub(/^CG GFLOPS=/, "", line); cgg[++ncg] = line + 0; cgi[ncg] = lastit
    } else if (line ~ /^BICGSTAB GFLOPS=/) {
      sub(/^BICGSTAB GFLOPS=/, "", line); bgg[++nbg] = line + 0; bgi[nbg] = lastit
    }
  }
  close(path)
  if (ndg + nmg + ncg + nbg == 0) {
    printf "%-3s %-8s %-4s %-2s %-12s %-10s %-8s %-12s %9s %9s %10s %10s %3d %s\n", \
      idx, "-", prec, S, dims, R "x" T (dist != "" ? "@" dist : ""), geom, loc, "-", "-", "-", "-", 0, status " rc=" rc " " note
    next
  }
  emit("dslash", dg, ndg, du, ndu, 12)
  emit("mmat", mg, nmg, mu, nmu, 6)
  # Solver rows: GFLOPS only (QPhiX prints no time per call for them); iterations in the log.
  if (ncg > 0) { delete ue; emit("cg", cgg, ncg, ue, 0, 5) }
  if (nbg > 0) { delete ue; emit("bicgstab", bgg, nbg, ue, 0, 5) }
}
END {
  printf "\nBest per case, precision and volume per node (over layouts and soalens run):\n"
  for (k in bestorder) ord[bestorder[k]] = k
  for (i = 1; i <= nbest; i++) {
    k = ord[i]; split(k, p, SUBSEP)
    printf "  %-8s %-2s %-12s %9s GF/node  %9s us/call   %s\n", p[1], p[2], p[3], fmt(bestgf[k], 1), fmt(bestus[k], 1), bestlay[k]
  }
  printf "\nGrid Benchmark_usqcd layout on lq3 (8 ranks x 8 threads, geom 1.2.2.2; at G16/G24/G32 the local volume is L^4):\n"
  if (ngrid == 0) printf "  (not run)\n"
  for (i = 1; i <= ngrid; i++) printf "  %s\n", grid[i]
  printf "\nChroma production layout (64 ranks x 1 thread, geom 2.4.4.2, local 24x12x12x8 = the per-node box 48x48x48x16 of 48^3x96 on 6 nodes):\n"
  if (nprod == 0) printf "  (not run)\n"
  for (i = 1; i <= nprod; i++) printf "  %s\n", prod[i]
  if (nchk > 0) { printf "\nCorrectness checks (tests/t_clov_dslash against QDP++):\n"; for (i = 1; i <= nchk; i++) printf "  %s\n", checks[i] }
  if (nskip > 0) { printf "\nSkipped:\n"; for (i = 1; i <= nskip; i++) printf "  %s\n", skips[i] }
}
' "$MANIFEST" | tee "$TXT"
