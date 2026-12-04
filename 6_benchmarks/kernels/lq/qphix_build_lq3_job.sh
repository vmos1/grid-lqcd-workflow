#!/bin/bash
#SBATCH --job-name=qphix-tests-lq3-build
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/qphix_build_lq3_%j.log
# =============================================================================================
# qphix_build_lq3_job.sh -- build QPhiX's clover Dslash timing program (tests/time_clov_noqdp)
# for lq3 (2 x 32-core EPYC 9355, Zen 5, AVX-512, EL9), with the source, toolchain and settings of
# the QPhiX that our lq3 Chroma links (installs/external/chroma-cpu-lq3). It only builds; the
# timing runs are qphix_clov_bench_lq3_job.sh beside this file. It never submits anything.
#
# Settings mirrored from the production QPhiX (chromaform's cmake line, read back from
# builds/chroma-cpu-lq3/build/qphix-qdpxx-double-nd4-avx512/CMakeCache.txt; this job prints both):
#   source     builds/chroma-cpu-lq3/src/qphix, devel 04f5ee7 (2024-03-20), COPIED to
#              builds/qphix-tests-lq3/src/qphix (the production tree is only read)
#   toolchain  machines/lq.sh LQ_TARGET=cpu: spack gcc 15.3 through Grid-CPU's OpenMPI 4.1.8 wrappers,
#              cmake 3.31.8 from installs/external/buildtools-lq3
#   flags      CXX "-O3 -march=znver5 -fopenmp -std=c++14 <libxml2 -I>", C "... -std=gnu17",
#              LD "-O3 -fopenmp -L<openblas> -Wl,-rpath,<openblas>"
#   QPhiX      isa=avx512 clover=TRUE tm_clover=TRUE cean=FALSE qdpalloc=FALSE qdpjit=FALSE, QDP++ =
#              installs/external/chroma-cpu-lq3/qdpxx-double-nd4 (parscalar: QMP comms, plain MPI
#              calls in the kernels), no compression and soalen are run-time choices of the program
#   changed    testing=ON (production: OFF), so tests/ builds; only the targets below are made.
#
# CODEGEN (environment at submission):
#   import   (default) link the production install's libqphix_codegen.a and its generated kernel
#            headers (installs/external/chroma-cpu-lq3/qphix-qdpxx-double-nd4-avx512, read only, via
#            QPhiX's own -DQPHIX_CODEGEN option): the timed kernels are the very objects Chroma
#            links; no Python needed; minutes to build.
#   rebuild  regenerate and compile the kernels from the copied source (Python 3.12 + jinja2 from
#            builds/chroma-cpu-lq3/pylib, as the production build), installed into this stage only.
#
# Targets: time_clov_noqdp (required: clover Dslash A^-1 D, even-odd operator, CG, BiCGStab timings;
# needs QDP++ only for its argument parser), then, non-fatal, t_clov_dslash (correctness against a
# QDP++ reference) and time_dslash_noqdp (Wilson Dslash timings).
# Last step: a 16^4 smoke run of time_clov_noqdp (1 rank x 16 threads, about 10 s) through
# srun --mpi=pmix; a failure fails the job, so a run job queued with afterok never starts.
#
# Output: builds/qphix-tests-lq3/
#   src/qphix                copy of the production source
#   build-<CODEGEN>/         cmake build tree; binaries in build-<CODEGEN>/tests/
#   install-<CODEGEN>/       CMAKE_INSTALL_PREFIX (rebuild puts the kernel library here; import: unused)
#   cmake-<CODEGEN>.log, smoke-<CODEGEN>-<job>.log, PROVENANCE.txt (one block appended per job)
# A re-run resumes in the same build tree.
#
# Submit:  sbatch grid-lqcd-workflow/6_benchmarks/kernels/lq/qphix_build_lq3_job.sh
# Other knobs: JOBS (make -j, default 32), OPTIONAL_TARGETS (empty: none), SMOKE=0, STAGE (under builds/),
#   REQUIRED_TARGET (default time_clov_noqdp; time_dslash_noqdp for the Wilson Dslash, also smoke-run),
#   EXTRA_CXXFLAGS (default empty; appended to the C++ flags, recorded apart from the production check).
# Wilson Dslash (2026-12-04): GCC 15 rejects include/qphix/wilson.h (line 82 calls assert without
#   <cassert>; job 1369871), so build it in its own stage, leaving the clover binary untouched:
#   sbatch --qos=test --mem=500G --time=00:20:00 --export="ALL,STAGE=$ROOT/builds/qphix-tests-lq3-wilson,
#     REQUIRED_TARGET=time_dslash_noqdp,OPTIONAL_TARGETS=,EXTRA_CXXFLAGS=-include cassert" <this script>
#   The kernels still come from the production libqphix_codegen.a (it holds dslash_plus_vec and the
#   other Wilson kernels).
# =============================================================================================
set -euo pipefail

ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WF=$ROOT/grid-lqcd-workflow
SELF=$WF/6_benchmarks/kernels/lq/qphix_build_lq3_job.sh
BASE_SRC=$ROOT/builds/chroma-cpu-lq3/src/qphix
BASE_CACHE=$ROOT/builds/chroma-cpu-lq3/build/qphix-qdpxx-double-nd4-avx512/CMakeCache.txt
BASE_PREFIX=$ROOT/installs/external/chroma-cpu-lq3
QPHIX_PROD=$BASE_PREFIX/qphix-qdpxx-double-nd4-avx512
QDPXX_DIR=$BASE_PREFIX/qdpxx-double-nd4
BUILDTOOLS=$ROOT/installs/external/buildtools-lq3
PYLIB=$ROOT/builds/chroma-cpu-lq3/pylib
PYTHON=${PYTHON:-$HOME/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12}
STAGE=${STAGE:-$ROOT/builds/qphix-tests-lq3}
CODEGEN=${CODEGEN:-import}
JOBS=${JOBS:-32}
REQUIRED_TARGET=${REQUIRED_TARGET:-time_clov_noqdp}
OPTIONAL_TARGETS=${OPTIONAL_TARGETS-t_clov_dslash time_dslash_noqdp}
EXTRA_CXXFLAGS=${EXTRA_CXXFLAGS:-}
SMOKE=${SMOKE:-1}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }

[ -n "${SLURM_JOB_ID:-}" ] || die "runs only inside a Slurm job on lq3: sbatch $SELF"
case $CODEGEN in import|rebuild) ;; *) die "CODEGEN=$CODEGEN: import or rebuild" ;; esac
case $STAGE in "$ROOT"/builds/?*) ;; *) die "STAGE=$STAGE must lie under $ROOT/builds" ;; esac
case $STAGE in "$ROOT"/builds/chroma-cpu-lq3*) die "STAGE=$STAGE is the production Chroma tree; refusing" ;; esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer, got '$JOBS'"
case $REQUIRED_TARGET in time_clov_noqdp|time_dslash_noqdp) ;; *) die "REQUIRED_TARGET=$REQUIRED_TARGET: time_clov_noqdp or time_dslash_noqdp" ;; esac

SRC=$STAGE/src/qphix
BUILD=$STAGE/build-$CODEGEN
PREFIX=$STAGE/install-$CODEGEN
PROV=$STAGE/PROVENANCE.txt

echo "=== qphix tests build: job $SLURM_JOB_ID on $(hostname), $(date), CODEGEN=$CODEGEN JOBS=$JOBS"
echo "    stage $STAGE"

# ---- 1. Toolchain: lq3's (EL9 only; lq.sh refuses elsewhere), build tools first on PATH ------------
LQ_TARGET=cpu source "$WF/machines/lq.sh" || die "sourcing machines/lq.sh (LQ_TARGET=cpu) failed"
set -u
export PATH=$BUILDTOOLS/bin:$PATH
command -v cmake >/dev/null || die "no cmake on PATH (expected $BUILDTOOLS/bin/cmake)"
command -v xml2-config >/dev/null || die "no xml2-config on PATH (expected $BUILDTOOLS/bin/xml2-config)"
OPENBLAS=$(spack find --paths openblas | awk '/^openblas/ {print $2}')
[ -f "$OPENBLAS/lib/libopenblas.so" ] || die "spack openblas not found (OPENBLAS='$OPENBLAS')"
MPICC=$LQ_CPU_MPI_ROOT/bin/mpicc
MPICXX=$LQ_CPU_MPI_ROOT/bin/mpicxx
[ -x "$MPICXX" ] && [ -x "$MPICC" ] || die "no MPI wrappers in $LQ_CPU_MPI_ROOT/bin"
XML_CFLAGS=$(xml2-config --cflags)
CXXFLAGS_Q="-O3 -march=znver5 -fopenmp -std=c++14 $XML_CFLAGS"
CFLAGS_Q="-O3 -march=znver5 -fopenmp -std=gnu17 $XML_CFLAGS"
LDFLAGS_Q="-O3 -fopenmp -L$OPENBLAS/lib -Wl,-rpath,$OPENBLAS/lib"
# What cmake gets: the production flags (checked below) plus EXTRA_CXXFLAGS, if any.
CXXFLAGS_BUILD="$CXXFLAGS_Q${EXTRA_CXXFLAGS:+ $EXTRA_CXXFLAGS}"
# sed -n 1p, not head -1: head may close the pipe early, and under pipefail the writer's SIGPIPE
# would end this set -e script.
CXX_VERSION=$("$MPICXX" --version 2>&1 | sed -n 1p)
MPI_VERSION=$(mpirun --version 2>&1 | sed -n 1p)
CMAKE_VERSION=$(cmake --version | sed -n 1p)
echo "    compiler $MPICXX ($CXX_VERSION), $MPI_VERSION, $CMAKE_VERSION"

# The production QPhiX's flags, read back from its CMakeCache: ours must be the same.
prod_cache() { sed -n "s#^$1:[A-Z]*=##p" "$BASE_CACHE" | sed -n 1p; }
FLAG_CHECK="production CMakeCache not readable ($BASE_CACHE)"
if [ -r "$BASE_CACHE" ]; then
  FLAG_CHECK=same
  for pair in "CMAKE_CXX_FLAGS|$CXXFLAGS_Q" "CMAKE_C_FLAGS|$CFLAGS_Q" "CMAKE_EXE_LINKER_FLAGS|$LDFLAGS_Q" \
              "CMAKE_CXX_COMPILER|$MPICXX" "isa|avx512" "clover|TRUE" "tm_clover|TRUE"; do
    key=${pair%%|*} ours=${pair#*|} theirs=$(prod_cache "${pair%%|*}")
    printf '    %-22s ours:       %s\n    %-22s production: %s\n' "$key" "$ours" "" "$theirs"
    [ "$ours" = "$theirs" ] || { FLAG_CHECK=DIFFERENT; warn "$key differs from the production QPhiX build"; }
  done
fi

# ---- 2. Source: a copy of the production tree (never built in place) -------------------------------
[ -d "$BASE_SRC" ] || die "production QPhiX source $BASE_SRC missing"
if [ ! -d "$SRC" ]; then
  echo "    copying $BASE_SRC -> $SRC"
  mkdir -p "$STAGE/src"
  cp -a "$BASE_SRC" "$STAGE/src/"
fi
SRC_HEAD=$(git -C "$SRC" rev-parse HEAD)
BASE_HEAD=$(git -C "$BASE_SRC" rev-parse HEAD)
[ "$SRC_HEAD" = "$BASE_HEAD" ] || die "copied source at $SRC_HEAD, production source at $BASE_HEAD"
SRC_DIRTY=$(git --no-optional-locks -C "$SRC" status --porcelain --untracked-files=no | wc -l)
echo "    source $SRC at $SRC_HEAD ($SRC_DIRTY tracked modifications)"

# ---- 3. Configure ------------------------------------------------------------------------------------
CMAKE_ARGS=(-S "$SRC" -B "$BUILD" -G "Unix Makefiles"
  -DCMAKE_C_COMPILER="$MPICC" -DCMAKE_CXX_COMPILER="$MPICXX"
  -DCMAKE_C_FLAGS="$CFLAGS_Q" -DCMAKE_CXX_FLAGS="$CXXFLAGS_BUILD" -DCMAKE_EXE_LINKER_FLAGS="$LDFLAGS_Q"
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
  -DQDPXX_DIR="$QDPXX_DIR" -DQDPXX_CONFIG="$QDPXX_DIR/bin/qdp++-config"
  -Disa=avx512 -Dclover=TRUE -Dtm_clover=TRUE -Dcean=FALSE -Dqdpalloc=FALSE -Dqdpjit=FALSE
  -Dtesting=ON
  -Dhost_cxx="$MPICXX" -Dhost_cxxflags= -Drecursive_jN="$JOBS")
case $CODEGEN in
  import)
    [ -f "$QPHIX_PROD/lib/libqphix_codegen.a" ] || die "no $QPHIX_PROD/lib/libqphix_codegen.a"
    [ -f "$QPHIX_PROD/include/qphix_codegen/clov_dslash_generated.h" ] ||
      die "no generated kernel headers in $QPHIX_PROD/include/qphix_codegen"
    CODEGEN_LIB=$QPHIX_PROD/lib/libqphix_codegen.a
    CMAKE_ARGS+=(-DQPHIX_CODEGEN="$QPHIX_PROD")
    ;;
  rebuild)
    export PYTHONPATH=$PYLIB PIP_NO_INDEX=1
    PYTHONPATH=$PYLIB "$PYTHON" -c 'import jinja2, markupsafe' ||
      die "$PYTHON cannot import jinja2/markupsafe with PYTHONPATH=$PYLIB"
    CODEGEN_LIB=$PREFIX/lib/libqphix_codegen.a
    CMAKE_ARGS+=(-DPYTHON_EXECUTABLE="$PYTHON")
    ;;
esac
mkdir -p "$BUILD"
echo
echo "==== configure ($(date +%T))"
printf '%q ' cmake "${CMAKE_ARGS[@]}"; echo
cmake "${CMAKE_ARGS[@]}" 2>&1 | tee "$STAGE/cmake-$CODEGEN.log" || die "cmake configure failed (log $STAGE/cmake-$CODEGEN.log)"
grep -q -E '^#define QPHIX_PARSCALAR' "$BUILD/include/qphix/qphix_config_internal.h" ||
  die "QPhiX did not configure for parscalar (QMP) comms: see $BUILD/include/qphix/qphix_config_internal.h"
grep -q -E '^#define QPHIX_AVX512_SOURCE' "$BUILD/include/qphix/qphix_config_internal.h" ||
  die "QPhiX did not configure for AVX-512"

# ---- 4. Build ----------------------------------------------------------------------------------------
echo
echo "==== make $REQUIRED_TARGET ($(date +%T))"
make -C "$BUILD" -j "$JOBS" "$REQUIRED_TARGET" || die "required target $REQUIRED_TARGET failed (errors above)"
OPT_STATUS=""
for t in $OPTIONAL_TARGETS; do
  echo
  echo "==== make $t, optional ($(date +%T))"
  if make -C "$BUILD" -k -j "$JOBS" "$t"; then OPT_STATUS+=" $t=ok"; else OPT_STATUS+=" $t=FAILED"; warn "optional target $t failed"; fi
done
echo "==== make done ($(date +%T))"

# ---- 5. Loader check and hashes ------------------------------------------------------------------------
BIN_LINES=()
for t in "$REQUIRED_TARGET" $OPTIONAL_TARGETS; do
  b=$BUILD/tests/$t
  [ -x "$b" ] || continue
  LDD_OUT=$(ldd "$b" 2>&1) || die "ldd failed on $b: $LDD_OUT"
  if grep -q 'not found' <<< "$LDD_OUT"; then
    grep 'not found' <<< "$LDD_OUT" >&2
    die "ldd reports unresolved libraries for $b"
  fi
  LIBMPI=$(grep -o -m1 '/[^ ]*libmpi\.so[^ ]*' <<< "$LDD_OUT" || true)
  case $LIBMPI in "$LQ_CPU_MPI_ROOT"/lib/*) ;; *) die "$b loads libmpi from '$LIBMPI', expected $LQ_CPU_MPI_ROOT/lib" ;; esac
  BIN_LINES+=("binary:     $b  sha256=$(sha256sum "$b" | cut -d' ' -f1)  bytes=$(stat -c %s "$b")")
done
COMPILE_FLAGS=$(sed -n 's/^CXX_FLAGS = //p' "$BUILD/tests/CMakeFiles/$REQUIRED_TARGET.dir/flags.make" 2>/dev/null | sed -n 1p || true)

# ---- 6. Smoke run: 16^4, 1 rank x 16 threads, double, soalen 8, 20 iterations of the clover Dslash ----
SMOKE_RESULT="not run (SMOKE=$SMOKE)"
if [ "$SMOKE" = 1 ]; then
  SMOKE_LOG=$STAGE/smoke-$CODEGEN-$SLURM_JOB_ID.log
  echo
  echo "==== smoke run ($(date +%T)) -> $SMOKE_LOG"
  export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close
  SMOKE_CMD=(timeout -k 30s 300s srun --mpi=pmix --nodes=1 --ntasks=1 --cpus-per-task=16 --cpu-bind=cores
             --kill-on-bad-exit=1 "$BUILD/tests/$REQUIRED_TARGET"
             -x 16 -y 16 -z 16 -t 16 -by 4 -bz 4 -pxy 1 -pxyz 0 -minct 1 -c 16 -sy 1 -sz 1
             -prec d -soalen 8 -geom 1 1 1 1 -i 20 -dslash)
  { printf 'CMD '; printf '%q ' "${SMOKE_CMD[@]}"; echo; } > "$SMOKE_LOG"
  rc=0
  "${SMOKE_CMD[@]}" >> "$SMOKE_LOG" 2>&1 || rc=$?
  n=$(grep -c 'GFLOPS total' "$SMOKE_LOG" || true)
  grep -E 'Performance:|usec/iteration' "$SMOKE_LOG" | sed -n 1,4p || true
  if [ "$rc" -eq 0 ] && [ "$n" -eq 12 ]; then
    SMOKE_RESULT="ok: 12 of 12 Dslash timings ($(grep -m1 -o '[0-9.e+]* GFLOPS total' "$SMOKE_LOG"), 16^4, 1x16, d, soalen 8)"
  else
    SMOKE_RESULT="FAILED: exit $rc, $n of 12 Dslash timings, log $SMOKE_LOG"
  fi
  echo "    smoke: $SMOKE_RESULT"
fi

# ---- 7. Provenance ------------------------------------------------------------------------------------
{
  echo "# qphix-tests-lq3: QPhiX test programs for lq3 ($SELF)"
  echo "built:      $(date '+%Y-%m-%d %H:%M:%S %Z') on $(hostname), job $SLURM_JOB_ID"
  echo "script:     $SELF  sha256=$(sha256sum "$SELF" | cut -d' ' -f1)"
  echo "workflow:   $(git -C "$WF" rev-parse --short HEAD 2>/dev/null || echo '?') ($(git -C "$WF" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?'))"
  echo "source:     $SRC  commit $SRC_HEAD  ($SRC_DIRTY tracked modifications), copy of $BASE_SRC"
  echo "codegen:    $CODEGEN  $CODEGEN_LIB  sha256=$(sha256sum "$CODEGEN_LIB" 2>/dev/null | cut -d' ' -f1)"
  echo "toolchain:  $MPICXX ($CXX_VERSION); $MPI_VERSION; $CMAKE_VERSION"
  echo "flags:      CXX=$CXXFLAGS_Q"
  echo "            C=$CFLAGS_Q"
  echo "            LD=$LDFLAGS_Q"
  echo "            vs production CMakeCache: $FLAG_CHECK"
  echo "extra:      EXTRA_CXXFLAGS='$EXTRA_CXXFLAGS' (not in production; appended to CXX)"
  echo "compile:    $REQUIRED_TARGET CXX_FLAGS = $COMPILE_FLAGS"
  printf 'cmake:      '; printf '%q ' cmake "${CMAKE_ARGS[@]}"; echo
  echo "targets:    $REQUIRED_TARGET=ok$OPT_STATUS"
  printf '%s\n' "${BIN_LINES[@]}"
  echo "smoke:      $SMOKE_RESULT"
  echo
} >> "$PROV"
echo
echo "==== provenance appended to $PROV"
tail -n 20 "$PROV"
case $SMOKE_RESULT in FAILED*) die "smoke run failed: $SMOKE_RESULT" ;; esac
echo "=== done $(date)"
