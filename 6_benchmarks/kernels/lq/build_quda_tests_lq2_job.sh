#!/bin/bash
#SBATCH --job-name=quda-tests-lq2-build
#SBATCH --partition=lq1_cpu
#SBATCH --account=nplqcd.lq1_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=intel6248
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/quda_tests_lq2_build_%j.log
#
# Build QUDA's dslash_test (and invert_test, which costs one more source file and a link) for lq2
# (4 x A100-SXM4-80GB per node, sm_80, EL8), from the exact QUDA source of the lq2 production Chroma,
# with its toolchain, on one lq1 node (EL8 like lq2, same /srv/software/el8 tree; nvcc needs no GPU).
# The binaries are used by quda_dslash_bench.sh beside this file (Wilson-clover kernel benchmark).
#
# Source and toolchain: those of installs/external/chroma-gpu-lq2 (PROVENANCE.txt there;
# 1_build_chroma/lq/build_chroma_gpu.sh built it):
#   QUDA       b6998853f6b605e22d67ea2ddfa3cab0d752679a, the production tree builds/chroma-gpu-lq2/src/quda
#              copied as it is: chromaform's two working-tree edits included (cmake/CPM.cmake without its
#              file(DOWNLOAD) of CPM, and an unused HIP cmake line), so QUDA reports b6998853f-dirty
#              exactly as production. The copy's `git diff` must equal production's.
#   CCCL       v3.1.4 (commit 4872515b), a copy of builds/chroma-gpu-lq2/src/cccl, given to CPM with
#              CPM_CCCL_SOURCE as in production.
#   CPM        v0.40.2 tag archive's cmake/CPM.cmake (sha256 d0169433..., production's file), copied to
#              STAGE/cpm-cache/cpm/CPM_0.40.2.cmake, where the edited cmake/CPM.cmake includes it from.
#   Eigen      3.4.0 unpacked from builds/downloads/eigen-3.4.0.tar.bz2 (sha256 checked).
#   toolchain  machines/lq.sh's gpu set (gompi/2023a = GCC 12.3.0 + Open MPI 4.1.5, cuda/12.2.1 through
#              ucx_cuda/1.14.1_cuda_12.2.1, ucc_cuda/1.2.0_cuda_12.2.1) + cmake/3.27.2; CC/CXX = gompi's
#              mpicc/mpicxx (also nvcc's host compiler), CMAKE_BUILD_TYPE=RELEASE, -march=znver3 -O3 (lq2's
#              Zen 3 CPUs; nothing built here runs on this Intel build node), QUDA_GPU_ARCH=sm_80, static
#              libquda, QUDA_PRECISION=14 (double, single, half), QUDA_RECONSTRUCT=7 (18, 12, 8),
#              dynamic + compressed clover, MMA on: all as production.
# Differences from production, each deliberate:
#   comms      QUDA_MPI=ON, QUDA_QMP=OFF (production: QMP). Native MPI needs no further library and is what
#              the Perlmutter dslash_test companion used (quda-install-mpi, -DMPI_COMMS). Both QUDA comm
#              layers post the same persistent MPI point-to-point messages; QUDA_ENABLE_GDR/P2P act on both.
#   QDP-JIT    off (QUDA_QDPJIT, QUDA_INTERFACE_QDPJIT): QUDA's tests cannot run in a QDP-JIT build.
#   multigrid  off: the bulk of QUDA's compile time; the fine-grid Wilson/clover kernels do not change.
#   Dirac      Wilson and clover only (QUDA_DIRAC_DEFAULT_OFF=ON); production also had laplace and covdev.
#   flags      CMAKE_CXX_FLAGS without production's -DQDP_THRUSTALIGN (a QDP-JIT define QUDA never reads),
#              no CMAKE_EXE_LINKER_FLAGS=-L<cuda root> (chromaform's, links nothing).
# Offline: lq1 compute nodes cannot download. Every source is copied from local trees; the network is
# fenced (dead proxy, git file:// only), so a slip fails instead of downloading.
# Read only: builds/chroma-gpu-lq2 (copied from, never written: GIT_OPTIONAL_LOCKS=0 keeps git from
# refreshing its index) and installs/. Everything is written under STAGE=builds/quda-tests-lq2.
#
# Re-run: staging steps are skipped once their marker (STAGE/src/.staged-<name>) exists; cmake and make
# resume in STAGE/build. Nothing is ever deleted: a half-staged source stops the job with the command
# for the user to remove it.
# make: -j JOBS (default: all cores, 40 on an Intel 6248 node, 190 GB); a failed make is retried once at
# half the jobs (an nvcc killed for memory), then the job stops.
# Times: production phase 2 (QMP + QDP-JIT x2 + QUDA with multigrid, -j24) took 15 min (job 1365986).
# Expected here: copies ~2-3 min, configure ~1-2 min, dslash_test ~10-20 min, invert_test ~1-2 min.
#
# Check only (login node or job; loads the modules, checks toolchain and sources, writes nothing):
#   CHECK_ONLY=1 bash grid-lqcd-workflow/6_benchmarks/kernels/lq/build_quda_tests_lq2_job.sh
# Build (the user submits):
#   sbatch grid-lqcd-workflow/6_benchmarks/kernels/lq/build_quda_tests_lq2_job.sh
set -euo pipefail

ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WORKFLOW=$ROOT/grid-lqcd-workflow
SELF=$WORKFLOW/6_benchmarks/kernels/lq/build_quda_tests_lq2_job.sh
PROD_SRC=$ROOT/builds/chroma-gpu-lq2/src          # production sources: READ ONLY
STAGE=${STAGE:-$ROOT/builds/quda-tests-lq2}
SRC=$STAGE/src
BUILD=$STAGE/build
LOGS=$STAGE/logs
CPM_CACHE=$STAGE/cpm-cache
PROVENANCE=$STAGE/PROVENANCE.txt
CHECK_ONLY=${CHECK_ONLY:-0}
JOBS=${JOBS:-$(nproc)}

QUDA_PIN=b6998853f6b605e22d67ea2ddfa3cab0d752679a
CCCL_PIN=4872515b07a7e21c0bdc8b7968d217c34c37857a     # tag v3.1.4
CPM_SHA256=d01694335209ddcf08c6638c23a03466911dde5be5302376b35ed1d89343789c
EIGEN_ARCHIVE=$ROOT/builds/downloads/eigen-3.4.0.tar.bz2
EIGEN_SHA256=b4c198460eba6f28d34894e3a5710998818515104d6e74e5cc331ce31e46e626
WANT_NVCC=/srv/software/el8/x86_64/hpc/cuda/12.2.1/bin/nvcc
WANT_MPI=/srv/software/el8/x86_64/eb/OpenMPI/4.1.5-GCC-12.3.0
EXTRA_MODULES=(cmake/3.27.2)
REQUIRED_TARGET=dslash_test
OPTIONAL_TARGETS=(invert_test)

# git reads the production trees without refreshing their index files.
export GIT_OPTIONAL_LOCKS=0

now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

load_env() {
  LQ_TARGET=gpu LQ_MPI_STACK=gompi source "$WORKFLOW/machines/lq.sh" || die "machines/lq.sh (gpu, gompi) failed"
  set +u
  module load "${EXTRA_MODULES[@]}" || { set -u; die "module load ${EXTRA_MODULES[*]} failed"; }
  set -u
  MPICC=${EBROOTOPENMPI:-}/bin/mpicc
  MPICXX=${EBROOTOPENMPI:-}/bin/mpicxx
  NVCC=$(command -v nvcc || true)
}

preflight() {
  local bad=0 v os
  ok()   { printf '  ok    %-14s %s\n' "$1" "$2"; }
  fail() { printf '  FAIL  %-14s %s\n' "$1" "$2"; bad=1; }
  os=$(. /etc/os-release && echo "${PRETTY_NAME} (VERSION_ID ${VERSION_ID})")
  printf -- '---- preflight on %s, %s, %s, job %s\n' "$(hostname)" "$os" "$(now)" "${SLURM_JOB_ID:-none}"
  printf '  cpu   %s, %s CPUs, %s GB\n' "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)" "$(nproc)" \
    "$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)"
  if grep -q '^VERSION_ID="8' /etc/os-release && [[ -d /srv/software/el8/x86_64 ]]; then
    ok os "$os"
  else
    die "not an EL8 node with /srv/software/el8 ($os): build on lq1 (EL8), as lq2 runs EL8"
  fi
  load_env
  printf '  modules: %s\n' "$(module -t list 2>&1 | tr '\n' ' ')"
  [[ "$NVCC" == "$WANT_NVCC" ]] && ok nvcc "$NVCC ($(nvcc --version | tail -1))" || fail nvcc "'$NVCC', want $WANT_NVCC"
  if [[ "$MPICC" == "$WANT_MPI/bin/mpicc" && -x "$MPICC" && -x "$MPICXX" ]]; then
    ok mpicxx "$MPICXX ($("$MPICXX" --version | head -1))"
  else
    fail mpicxx "'$MPICXX', want $WANT_MPI/bin/mpicxx"
  fi
  v=$(gcc -dumpfullversion 2>/dev/null || true)
  [[ "$v" == 12.3.0 ]] && ok gcc "$(command -v gcc) $v" || fail gcc "'$v', want 12.3.0"
  if command -v cmake >/dev/null 2>&1; then
    v=$(cmake --version | awk 'NR==1 {print $3}')
    case $v in 3.2[4-9].*|3.3[0-9].*) ok cmake "$v ($(command -v cmake))" ;; *) fail cmake "$v (want 3.24-3.x)" ;; esac
  else
    fail cmake "none on PATH (module cmake/3.27.2)"
  fi
  for v in make git tar sha256sum readelf; do
    command -v "$v" >/dev/null 2>&1 && ok "$v" "$(command -v "$v")" || fail "$v" "none on PATH"
  done
  # Production sources (read only), each at its pin.
  v=$(git -C "$PROD_SRC/quda" rev-parse HEAD 2>/dev/null || echo none)
  [[ "$v" == "$QUDA_PIN" ]] && ok "prod quda" "$PROD_SRC/quda at $v" || fail "prod quda" "$PROD_SRC/quda at '$v', want $QUDA_PIN"
  v=$(git -C "$PROD_SRC/cccl" rev-parse HEAD 2>/dev/null || echo none)
  [[ "$v" == "$CCCL_PIN" ]] && ok "prod cccl" "$PROD_SRC/cccl at $v" || fail "prod cccl" "$PROD_SRC/cccl at '$v', want $CCCL_PIN"
  v=$(sha "$PROD_SRC/cpm/cmake/CPM.cmake" 2>/dev/null || echo none)
  [[ "$v" == "$CPM_SHA256" ]] && ok "prod cpm" "$PROD_SRC/cpm/cmake/CPM.cmake sha256 ok" || fail "prod cpm" "sha256 '$v', want $CPM_SHA256"
  v=$(sha "$EIGEN_ARCHIVE" 2>/dev/null || echo none)
  [[ "$v" == "$EIGEN_SHA256" ]] && ok eigen "$EIGEN_ARCHIVE sha256 ok" || fail eigen "$EIGEN_ARCHIVE sha256 '$v'"
  if grep -q 'file(DOWNLOAD' "$PROD_SRC/quda/cmake/CPM.cmake"; then
    fail "prod CPM.cmake" "$PROD_SRC/quda/cmake/CPM.cmake still downloads CPM (chromaform's edit missing)"
  else
    ok "prod CPM.cmake" "no file(DOWNLOAD) (chromaform's edit present)"
  fi
  if [[ -x "$BUILD/tests/$REQUIRED_TARGET" ]]; then
    printf '  note  %-14s %s\n' binary "$BUILD/tests/$REQUIRED_TARGET exists (a build resumes and relinks only if needed)"
  fi
  (( bad == 0 )) || die "preflight failed; nothing was staged or built"
  printf -- '---- preflight passed\n'
}

fence_network() {
  export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 ftp_proxy=http://127.0.0.1:9
  export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy GIT_ALLOW_PROTOCOL=file
  unset no_proxy NO_PROXY
}

# stage_copy NAME PIN: copy PROD_SRC/NAME to SRC/NAME (cp -a, .git included) and check its HEAD.
stage_copy() {
  local name=$1 pin=$2 dst=$SRC/$1 head
  if [[ -f "$SRC/.staged-$name" ]]; then
    head=$(git -C "$dst" rev-parse HEAD)
    [[ "$head" == "$pin" ]] || die "$dst is at $head, want $pin"
    printf 'already staged: %-6s %s\n' "$name" "$head"
    return
  fi
  [[ -e "$dst" ]] && die "$dst exists without a finished staging ($SRC/.staged-$name missing). Inspect it; to discard it yourself: rm -rf $dst"
  printf 'copying %s -> %s (%s)\n' "$PROD_SRC/$name" "$dst" "$(now)"
  cp -a "$PROD_SRC/$name" "$dst"
  head=$(git -C "$dst" rev-parse HEAD)
  [[ "$head" == "$pin" ]] || die "copy $dst is at $head, want $pin"
  : > "$SRC/.staged-$name"
  printf 'staged: %-6s %s (%s)\n' "$name" "$head" "$(now)"
}

stage() {
  mkdir -p "$SRC" "$LOGS" "$CPM_CACHE/cpm"
  stage_copy quda "$QUDA_PIN"
  stage_copy cccl "$CCCL_PIN"
  # The QUDA copy must carry exactly production's working-tree edits.
  local d_prod d_ours
  d_prod=$(git -C "$PROD_SRC/quda" diff | sha256sum | cut -d' ' -f1)
  d_ours=$(git -C "$SRC/quda" diff | sha256sum | cut -d' ' -f1)
  [[ "$d_prod" == "$d_ours" ]] || die "git diff of $SRC/quda ($d_ours) differs from production's ($d_prod)"
  grep -q 'file(DOWNLOAD' "$SRC/quda/cmake/CPM.cmake" && die "$SRC/quda/cmake/CPM.cmake would download CPM"
  if [[ ! -f "$SRC/.staged-eigen" ]]; then
    [[ -e "$SRC/eigen" ]] && die "$SRC/eigen exists without $SRC/.staged-eigen. To discard it yourself: rm -rf $SRC/eigen"
    printf '%s  %s\n' "$EIGEN_SHA256" "$EIGEN_ARCHIVE" | sha256sum --check --quiet || die "eigen: sha256 mismatch"
    mkdir -p "$SRC/eigen"
    tar -xjf "$EIGEN_ARCHIVE" -C "$SRC/eigen" --strip-components=1 --no-same-owner
    [[ -f "$SRC/eigen/Eigen/Core" ]] || die "eigen: no Eigen/Core after unpacking"
    : > "$SRC/.staged-eigen"
  fi
  [[ -f "$CPM_CACHE/cpm/CPM_0.40.2.cmake" ]] || cp "$PROD_SRC/cpm/cmake/CPM.cmake" "$CPM_CACHE/cpm/CPM_0.40.2.cmake"
  [[ "$(sha "$CPM_CACHE/cpm/CPM_0.40.2.cmake")" == "$CPM_SHA256" ]] || die "$CPM_CACHE/cpm/CPM_0.40.2.cmake: sha256 mismatch"
  {
    printf 'stage:      %s, job %s\n' "$(now)" "$SLURM_JOB_ID"
    printf '  quda      %s  commit %s (%s), copied from %s; git diff sha256=%s (= production)\n' "$SRC/quda" \
      "$(git -C "$SRC/quda" rev-parse HEAD)" "$(git -C "$SRC/quda" log -1 --format='%ad %s' --date=short)" "$PROD_SRC/quda" "$d_ours"
    git -C "$SRC/quda" status --porcelain | sed 's/^/            modified:/'
    printf '  cccl      %s  commit %s (tag v3.1.4), copied from %s\n' "$SRC/cccl" "$(git -C "$SRC/cccl" rev-parse HEAD)" "$PROD_SRC/cccl"
    printf '  cpm       %s  sha256=%s (copy of %s)\n' "$CPM_CACHE/cpm/CPM_0.40.2.cmake" "$CPM_SHA256" "$PROD_SRC/cpm/cmake/CPM.cmake"
    printf '  eigen     %s  from %s sha256=%s\n' "$SRC/eigen" "$EIGEN_ARCHIVE" "$EIGEN_SHA256"
  } >> "$PROVENANCE"
}

CMAKE_ARGS=()
set_cmake_args() {
  CMAKE_ARGS=(
    -S "$SRC/quda" -B "$BUILD" -G "Unix Makefiles"
    -DCMAKE_BUILD_TYPE=RELEASE
    -DCMAKE_INSTALL_PREFIX="$STAGE/install"
    -DCMAKE_C_COMPILER="$MPICC" -DCMAKE_CXX_COMPILER="$MPICXX" -DCMAKE_LINKER="$MPICXX"
    -DCMAKE_CUDA_COMPILER="$NVCC"
    "-DCMAKE_C_FLAGS=-march=znver3 -O3 -std=c11 -D_XOPEN_SOURCE=500"
    "-DCMAKE_CXX_FLAGS=-march=znver3 -O3"
    -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_80 -DCMAKE_CUDA_ARCHITECTURES=80
    -DQUDA_BUILD_SHAREDLIB=OFF
    -DQUDA_BUILD_ALL_TESTS=ON -DQUDA_CTEST_DISABLE_BENCHMARKS=ON
    -DQUDA_MPI=ON -DQUDA_QMP=OFF -DQUDA_QIO=OFF -DQUDA_QDPJIT=OFF -DQUDA_INTERFACE_QDPJIT=OFF
    -DQUDA_INTERFACE_QDP=ON -DQUDA_INTERFACE_MILC=OFF -DQUDA_INTERFACE_CPS=OFF -DQUDA_INTERFACE_TIFR=OFF
    -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON
    -DQUDA_DIRAC_DOMAIN_WALL=OFF -DQUDA_DIRAC_STAGGERED=OFF -DQUDA_DIRAC_TWISTED_MASS=OFF
    -DQUDA_DIRAC_TWISTED_CLOVER=OFF -DQUDA_DIRAC_CLOVER_HASENBUSCH=OFF -DQUDA_DIRAC_LAPLACE=OFF
    -DQUDA_DIRAC_COVDEV=OFF -DQUDA_DIRAC_DISTANCE_PRECONDITIONING=OFF
    -DQUDA_MULTIGRID=OFF
    -DQUDA_CLOVER_DYNAMIC=ON -DQUDA_CLOVER_RECONSTRUCT=ON
    -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7
    -DQUDA_DOWNLOAD_EIGEN=OFF -DEIGEN_INCLUDE_DIR="$SRC/eigen"
    -DQUDA_DOWNLOAD_USQCD=OFF -DQUDA_ARPACK=OFF -DQUDA_OPENBLAS=OFF
    -DCPM_SOURCE_CACHE="$CPM_CACHE" -DCPM_CCCL_SOURCE="$SRC/cccl"
  )
  # EXTRA_CMAKE_ARGS (whitespace-separated, appended last, so it overrides), e.g. production's
  # "-DQUDA_DIRAC_LAPLACE=ON -DQUDA_DIRAC_COVDEV=ON" should the Wilson+clover-only set fail to build.
  local extra=()
  read -r -a extra <<< "${EXTRA_CMAKE_ARGS:-}"
  CMAKE_ARGS+=("${extra[@]}")
}

configure() {
  local log=$LOGS/configure-$SLURM_JOB_ID.log t0=$SECONDS rc
  set_cmake_args
  {
    printf 'configure:  %s on %s, job %s\n' "$(now)" "$(hostname)" "$SLURM_JOB_ID"
    printf '  cmake'; printf ' %q' "${CMAKE_ARGS[@]}"; printf '\n'
  } >> "$PROVENANCE"
  printf -- '---- configure (%s), log %s\n' "$(now)" "$log"
  set +e
  cmake "${CMAKE_ARGS[@]}" > "$log" 2>&1
  rc=$?
  set -e
  grep -a -E '^-- QUDA 1\.|^-- QUDA_DSLASH_(FILENAME|PREC|RECONI)_LIST|^-- CPM: Adding package|^-- Found CCCL|^-- Found MPI|^-- QUDA_GPU_ARCH' "$log" |
    sed 's/^/  /' >> "$PROVENANCE" || true
  printf '  configure: exit %s after %s s\n' "$rc" "$(( SECONDS - t0 ))" >> "$PROVENANCE"
  if (( rc != 0 )); then tail -40 "$log" >&2; die "cmake configure failed (exit $rc); log $log"; fi
  grep -a -q -E '^-- CPM: Adding package CCCL.*'"$SRC/cccl" "$log" || die "CPM did not take CCCL from $SRC/cccl ($log)"
  grep -E '^QUDA_[A-Z_]+:' "$BUILD/CMakeCache.txt" > "$LOGS/cmakecache-quda-$SLURM_JOB_ID.txt" || true
}

# make_target TARGET: make -j JOBS, once more at -j JOBS/2 if that fails. Returns make's status.
make_target() {
  local t=$1 log=$LOGS/make-$1-$SLURM_JOB_ID.log j=$JOBS t0=$SECONDS rc
  printf -- '---- make %s -j%s (%s), log %s\n' "$t" "$j" "$(now)" "$log"
  set +e
  make -C "$BUILD" -j"$j" "$t" > "$log" 2>&1
  rc=$?
  if (( rc != 0 )); then
    j=$(( JOBS / 2 > 0 ? JOBS / 2 : 1 ))
    printf '  make %s failed (exit %s); errors:\n' "$t" "$rc"
    grep -a -E 'error|Error|Killed|signal' "$log" | head -20 | sed 's/^/    /'
    printf '  retrying at -j%s (%s)\n' "$j" "$(now)"
    make -C "$BUILD" -j"$j" "$t" >> "$log" 2>&1
    rc=$?
  fi
  set -e
  printf '  make %s: exit %s after %s s (final -j%s, log %s)\n' "$t" "$rc" "$(( SECONDS - t0 ))" "$j" "$log" | tee -a "$PROVENANCE"
  (( rc == 0 )) || tail -30 "$log" >&2
  return "$rc"
}

record_binary() {
  local bin=$BUILD/tests/$1 out=$LOGS/ldd-$1-$SLURM_JOB_ID.txt
  ldd "$bin" > "$out" 2>&1 || true
  {
    printf 'binary:     %s  sha256=%s  size=%s\n' "$bin" "$(sha "$bin")" "$(stat -c %s "$bin")"
    printf '  libmpi.so.40 -> %s\n' "$(awk '$1 == "libmpi.so.40" {print $3}' "$out")"
    printf '  not found:    %s (libcuda.so.1 / libnvidia-ml.so.1 are the driver, absent on lq1; checked on lq2 by the run)\n' \
      "$(grep 'not found' "$out" | awk '{print $1}' | xargs)"
    printf '  RUNPATH:      %s\n' "$(readelf -d "$bin" | grep -E 'R(UN)?PATH' | sed 's/.*\[\(.*\)\]/\1/' | xargs)"
  } >> "$PROVENANCE"
}

main() {
  if [[ "$CHECK_ONLY" == 1 ]]; then
    preflight
    printf 'CHECK_ONLY=1: nothing staged or built. Would build in %s with -j%s.\n' "$STAGE" "$JOBS"
    exit 0
  fi
  [[ -n "${SLURM_JOB_ID:-}" ]] || die "the build runs only inside a Slurm job (sbatch $SELF); CHECK_ONLY=1 checks anywhere"
  echo "=== job $SLURM_JOB_ID on $(hostname), $(now)"
  preflight
  fence_network
  mkdir -p "$STAGE" "$LOGS"
  [[ -f "$PROVENANCE" ]] || printf '# Provenance of builds/quda-tests-lq2 (QUDA dslash_test/invert_test for lq2), written by\n# %s\n' "$SELF" > "$PROVENANCE"
  {
    printf '\nbuild job:  %s on %s (%s; %s), job %s\n' "$(now)" "$(hostname)" "$(. /etc/os-release && echo "$PRETTY_NAME")" \
      "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)" "$SLURM_JOB_ID"
    printf '  script:   %s  sha256=%s (job copy %s sha256=%s)\n' "$SELF" "$(sha "$SELF")" "$0" "$(sha "$0")"
    printf '  workflow: %s (%s)\n' "$(git -C "$WORKFLOW" rev-parse --short HEAD 2>/dev/null || echo '?')" \
      "$(git -C "$WORKFLOW" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
    printf '  modules:  %s\n' "$(module -t list 2>&1 | tr '\n' ' ')"
    printf '  CC=%s  CXX=%s (%s; --showme: %s)\n' "$MPICC" "$MPICXX" "$("$MPICXX" --version | head -1)" "$("$MPICXX" --showme)"
    printf '  nvcc:     %s (%s)\n' "$NVCC" "$(nvcc --version | tail -1)"
    printf '  mpi:      %s (%s)\n' "$WANT_MPI" "$(mpirun --version 2>&1 | head -1)"
    printf '  cmake:    %s (%s)\n  make -j:  %s\n' "$(cmake --version | head -1)" "$(command -v cmake)" "$JOBS"
  } >> "$PROVENANCE"
  stage
  configure
  make_target "$REQUIRED_TARGET" || die "make $REQUIRED_TARGET failed; see $LOGS"
  record_binary "$REQUIRED_TARGET"
  local t
  for t in "${OPTIONAL_TARGETS[@]}"; do
    if make_target "$t"; then record_binary "$t"; else printf 'WARNING: optional %s did not build (dslash_test is fine)\n' "$t"; fi
  done
  printf 'built:      %s\n' "$(now)" >> "$PROVENANCE"
  echo
  tail -n 40 "$PROVENANCE"
  echo "=== done $(now): $BUILD/tests/$REQUIRED_TARGET"
}

main "$@"
