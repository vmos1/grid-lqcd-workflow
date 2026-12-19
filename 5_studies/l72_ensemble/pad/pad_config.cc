/*************************************************************************************
    pad_config.cc: periodic padding of a gauge configuration to a larger lattice.

    Purpose: a start configuration for HMC on a larger volume (e.g. 72^3x144 from a
    64^3x128 configuration of the same action), the seams then healed by warm-up trajectories.

      U'_mu(x) = U_mu(x mod L)   for every site x of the larger lattice L' >= L.

    Every plaquette whose base site lies in the box [0,L)^4 is a plaquette of the source
    (slice L is a copy of slice 0, as periodicity requires); in each direction d the
    plaquettes in the (d,nu) planes with base slice x_d = L'_d - 1 are not (the seam).

    Steps:
      1. read the source (ILDG/SciDAC LIME, or NERSC) on the source grid;
      2. Landau gauge fix it (Fourier-accelerated steepest descent; a gauge transformation,
         so no observable changes: it only makes the two faces meeting at each seam smooth).
         The fixer's accumulated transformation is projected on SU(3) and applied to the
         source links, so the result is an exact gauge transform whatever the fixer's
         rounding. Step size: Grid's alpha multiplies the full step (twice the alpha/2 of
         Davies et al.); 0.1 diverges on a beta 6.1 configuration, default 0.05;
      3. write it as a raw lexicographic IEEE64BIG file (--work dir);
      4. build the padded raw file by copying whole sites, slab by slab in t, on all ranks;
      5. read the padded file on the target grid, check it, write ILDG (SciDAC checksums);
      6. read the ILDG file back and compare.

    Checks printed (lines starting "CHECK"):
      - gauge invariance: plaquette before and after the gauge fixing;
      - box: the plaquette of the padded field summed over base sites in [0,L)^4 equals
        the source's plaquette (exact up to rounding: tests the copy, wrap included);
      - read-back: plaquette and link trace of the written ILDG file.
    Seam profile (lines starting "SEAM", and --profile file): for each direction d and
    slice s, the mean plaquette of the (d,nu) planes with base slice s, for source and target.

    usage (mpi layout from Grid's --mpi, the same for both grids):
      pad_config --src IN --src-dims 64.64.64.128 --dst-dims 72.72.72.144 --out OUT.lime
                 --work DIR [--profile FILE] [--no-gfix] [--gfix-alpha 0.05]
                 [--gfix-maxiter 3000] [--gfix-tol 1e-10] [--seq N] [--desc TEXT]
                 --mpi a.b.c.d
    The intermediate raw files in --work are kept (sizes: source and target volume x 576 B).
*************************************************************************************/
#include <Grid/Grid.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <iomanip>

using namespace Grid;

typedef PeriodicGimplR Gimpl;
typedef LorentzColourMatrixD SiteObj;  // file object: 4 x 3x3 complex double, 576 bytes

static Coordinate parseDims(const std::string &s)
{
  std::vector<int> v;
  GridCmdOptionIntVector(s, v);
  GRID_ASSERT(v.size() == (size_t)Nd);
  Coordinate c(Nd);
  for (int d = 0; d < Nd; d++) c[d] = v[d];
  return c;
}

static std::string dimsStr(const Coordinate &c)
{
  std::ostringstream o;
  for (int d = 0; d < Nd; d++) o << (d ? "." : "") << c[d];
  return o.str();
}

static void readConfig(const std::string &file, LatticeGaugeField &U)
{
  FILE *fp = std::fopen(file.c_str(), "rb");
  GRID_ASSERT(fp != nullptr);
  char magic[16] = {0};
  const size_t nread = std::fread(magic, 1, sizeof(magic), fp);
  std::fclose(fp);
  FieldMetaData header;
  if (nread >= 12 && std::memcmp(magic, "BEGIN_HEADER", 12) == 0) {
    NerscIO::readConfiguration<GaugeStatistics<Gimpl>>(U, header, file);
  } else {
    IldgReader IR;
    IR.open(file);
    IR.readConfiguration(U, header);
    IR.close();
  }
}

// prof[d][s]: mean Re tr/Nc of the plaquettes in the (d,nu) planes, nu != d, whose base site
// has x_d = s. site6 returns the sum over all six planes at each base site.
static std::vector<std::vector<RealD>> planeProfiles(const LatticeGaugeField &Umu, LatticeComplex &site6)
{
  GridBase *g = Umu.Grid();
  std::vector<LatticeColourMatrix> U(Nd, g);
  for (int mu = 0; mu < Nd; mu++) U[mu] = PeekIndex<LorentzIndex>(Umu, mu);
  std::vector<LatticeComplex> Pd(Nd, g);
  for (int d = 0; d < Nd; d++) Pd[d] = Zero();
  LatticeComplex tp(g);
  site6 = Zero();
  for (int mu = 1; mu < Nd; mu++) {
    for (int nu = 0; nu < mu; nu++) {
      WilsonLoops<Gimpl>::traceDirPlaquette(tp, U, mu, nu);
      Pd[mu] = Pd[mu] + tp;
      Pd[nu] = Pd[nu] + tp;
      site6 = site6 + tp;
    }
  }
  const Coordinate L = g->GlobalDimensions();
  const RealD vol = g->gSites();
  std::vector<std::vector<RealD>> prof(Nd);
  for (int d = 0; d < Nd; d++) {
    std::vector<TComplex> ss;
    sliceSum(Pd[d], ss, d);
    const RealD norm = (vol / L[d]) * (Nd - 1) * Nc;
    prof[d].resize(L[d]);
    for (int s = 0; s < L[d]; s++) prof[d][s] = TensorRemove(ss[s]).real() / norm;
  }
  return prof;
}

// Mean plaquette over the base sites in the box [0,box)^4.
static RealD boxPlaquette(const LatticeComplex &site6, const Coordinate &box)
{
  GridBase *g = site6.Grid();
  LatticeComplex m(g);
  m = site6;
  LatticeComplex zz(g);
  zz = Zero();
  LatticeInteger coor(g);
  RealD nsites = 1.0;
  for (int d = 0; d < Nd; d++) {
    LatticeCoordinate(coor, d);
    m = where(coor < Integer(box[d]), m, zz);
    nsites *= box[d];
  }
  return TensorRemove(sum(m)).real() / (nsites * (Nd * (Nd - 1) / 2) * Nc);
}

static void preadAll(int fd, char *buf, size_t n, off_t off)
{
  while (n > 0) {
    const ssize_t r = pread(fd, buf, n, off);
    GRID_ASSERT(r > 0);
    buf += r; n -= (size_t)r; off += r;
  }
}

static void pwriteAll(int fd, const char *buf, size_t n, off_t off)
{
  while (n > 0) {
    const ssize_t r = pwrite(fd, buf, n, off);
    GRID_ASSERT(r > 0);
    buf += r; n -= (size_t)r; off += r;
  }
}

// Build the padded raw file from the source raw file. Lexicographic order, x fastest;
// target site x' takes source site x' mod L. Rank r builds target time slices r, r+N, ...
static void padRawFile(GridBase *g, const std::string &src, const Coordinate &L,
                       const std::string &dst, const Coordinate &Lp)
{
  const size_t site = sizeof(SiteObj);
  const size_t src_slab = (size_t)L[0] * L[1] * L[2] * site;
  const size_t dst_slab = (size_t)Lp[0] * Lp[1] * Lp[2] * site;
  struct stat st;
  GRID_ASSERT(stat(src.c_str(), &st) == 0);
  GRID_ASSERT((size_t)st.st_size == src_slab * (size_t)L[3]);

  const int rank = g->ThisRank();
  const int nrank = g->ProcessorCount();
  if (rank == 0) {
    const int fd = open(dst.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    GRID_ASSERT(fd >= 0);
    GRID_ASSERT(ftruncate(fd, (off_t)(dst_slab * (size_t)Lp[3])) == 0);
    close(fd);
  }
  g->Barrier();

  const int fin = open(src.c_str(), O_RDONLY);
  const int fout = open(dst.c_str(), O_WRONLY);
  GRID_ASSERT(fin >= 0 && fout >= 0);
  std::vector<char> sbuf(src_slab), dbuf(dst_slab);
  for (int tp = rank; tp < Lp[3]; tp += nrank) {
    const int t = tp % L[3];
    preadAll(fin, sbuf.data(), src_slab, (off_t)((size_t)t * src_slab));
    for (int zp = 0; zp < Lp[2]; zp++) {
      for (int yp = 0; yp < Lp[1]; yp++) {
        const char *srow = sbuf.data() + (((size_t)(zp % L[2]) * L[1] + (yp % L[1])) * L[0]) * site;
        char *drow = dbuf.data() + (((size_t)zp * Lp[1] + yp) * Lp[0]) * site;
        for (int xp = 0; xp < Lp[0];) {
          const int x = xp % L[0];
          const int n = std::min(L[0] - x, Lp[0] - xp);
          std::memcpy(drow + (size_t)xp * site, srow + (size_t)x * site, (size_t)n * site);
          xp += n;
        }
      }
    }
    pwriteAll(fout, dbuf.data(), dst_slab, (off_t)((size_t)tp * dst_slab));
  }
  GRID_ASSERT(fsync(fout) == 0);
  close(fout);
  close(fin);
  g->Barrier();
}

static void printProfiles(const std::string &tag, const std::vector<std::vector<RealD>> &prof,
                          const Coordinate &Lsrc, std::ofstream *pf)
{
  const char *dn = "xyzt";
  for (int d = 0; d < Nd; d++) {
    const int Ld = prof[d].size();
    // bulk: the source's own slices, excluding the last one of the lattice (the seam on the
    // padded lattice)
    RealD bulk = 0.0;
    int nb = 0;
    for (int s = 0; s < std::min(Ld - 1, Lsrc[d] - 1); s++) { bulk += prof[d][s]; nb++; }
    bulk /= nb;
    std::cout << GridLogMessage << "SEAM " << tag << " dir " << dn[d] << " L " << Ld
              << std::setprecision(10) << " bulk_mean " << bulk
              << " last_slice(" << Ld - 1 << ") " << prof[d][Ld - 1]
              << " neighbours " << prof[d][Ld - 2] << " " << prof[d][0] << std::endl;
    if (pf) {
      for (int s = 0; s < Ld; s++)
        (*pf) << tag << " " << dn[d] << " " << s << " " << std::setprecision(12) << prof[d][s] << "\n";
    }
  }
}

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  char **b = argv, **e = argv + argc;
  auto need = [&](const char *opt) {
    if (!GridCmdOptionExists(b, e, opt)) {
      std::cout << GridLogError << "missing " << opt << std::endl;
      Grid_finalize();
      std::exit(1);
    }
    return GridCmdOptionPayload(b, e, opt);
  };
  const std::string src = need("--src");
  const Coordinate L = parseDims(need("--src-dims"));
  const Coordinate Lp = parseDims(need("--dst-dims"));
  const std::string out = need("--out");
  const std::string work = need("--work");
  const std::string profile = GridCmdOptionExists(b, e, "--profile") ? GridCmdOptionPayload(b, e, "--profile") : out + ".profile.txt";
  const bool gfix = !GridCmdOptionExists(b, e, "--no-gfix");
  double alpha = 0.05, tol = 1.0e-10;
  int maxiter = 3000, seq = 0;
  if (GridCmdOptionExists(b, e, "--gfix-alpha")) { std::string s = GridCmdOptionPayload(b, e, "--gfix-alpha"); GridCmdOptionFloat(s, alpha); }
  if (GridCmdOptionExists(b, e, "--gfix-tol")) { std::string s = GridCmdOptionPayload(b, e, "--gfix-tol"); GridCmdOptionFloat(s, tol); }
  if (GridCmdOptionExists(b, e, "--gfix-maxiter")) { std::string s = GridCmdOptionPayload(b, e, "--gfix-maxiter"); GridCmdOptionInt(s, maxiter); }
  if (GridCmdOptionExists(b, e, "--seq")) { std::string s = GridCmdOptionPayload(b, e, "--seq"); GridCmdOptionInt(s, seq); }
  std::string desc = GridCmdOptionExists(b, e, "--desc") ? GridCmdOptionPayload(b, e, "--desc") : std::string("");
  for (int d = 0; d < Nd; d++) GRID_ASSERT(Lp[d] >= L[d]);

  const std::string raw_src = work + "/pad_src.raw";
  const std::string raw_dst = work + "/pad_dst.raw";
  // usecond(), not GridStopWatch: Elapsed() asserts on a running stopwatch.
  const double t_start = usecond();
  auto stamp = [&](const std::string &what) {
    std::cout << GridLogMessage << "STEP " << what << " at " << std::fixed << std::setprecision(1)
              << (usecond() - t_start) * 1.0e-6 << " s" << std::defaultfloat << std::endl;
  };

  std::cout << GridLogMessage << "pad_config: " << src << " (" << dimsStr(L) << ") -> " << out << " ("
            << dimsStr(Lp) << "), gauge fix " << (gfix ? "Landau" : "none") << ", work " << work << std::endl;

  // ---- 1. read the source -------------------------------------------------------------
  GridCartesian *gS = SpaceTimeGrid::makeFourDimGrid(L, GridDefaultSimd(Nd, vComplex::Nsimd()), GridDefaultMpi());
  LatticeGaugeField Us(gS);
  readConfig(src, Us);
  const RealD plaq_src = WilsonLoops<Gimpl>::avgPlaquette(Us);
  const RealD ltr_src = WilsonLoops<Gimpl>::linkTrace(Us);
  std::cout << GridLogMessage << std::setprecision(12) << "SOURCE plaquette " << plaq_src << " link_trace " << ltr_src << std::endl;
  stamp("read source");

  // ---- 2. Landau gauge fix --------------------------------------------------------------
  std::string gfix_note = "no gauge fixing";
  if (gfix) {
    // The fixer transforms its copy of the links step by step; its Taylor exponential is not
    // exactly unitary for large steps. So keep only its accumulated transformation, project
    // that on SU(3), and apply it to the source links: an exact gauge transform of the source.
    LatticeGaugeField Uw(gS);
    Uw = Us;
    LatticeColourMatrix xform(gS);
    FourierAcceleratedGaugeFixer<Gimpl>::SteepestDescentGaugeFix(Uw, xform, alpha, maxiter, tol, tol, true, -1, false);
    LatticeColourMatrix xraw(gS);
    xraw = xform;
    SU<Nc>::ProjectOnSpecialGroup(xform);
    const RealD dx = std::sqrt(norm2(xform - xraw) / norm2(xraw));
    std::vector<LatticeColourMatrix> Umat(Nd, gS);
    for (int mu = 0; mu < Nd; mu++) Umat[mu] = PeekIndex<LorentzIndex>(Us, mu);
    SU<Nc>::GaugeTransform<Gimpl>(Umat, xform);
    for (int mu = 0; mu < Nd; mu++) PokeIndex<LorentzIndex>(Us, Umat[mu], mu);
    const RealD dw = std::sqrt(norm2(Us - Uw) / norm2(Uw));
    const RealD plaq_gf = WilsonLoops<Gimpl>::avgPlaquette(Us);
    const RealD ltr_gf = WilsonLoops<Gimpl>::linkTrace(Us);
    std::cout << GridLogMessage << std::setprecision(12) << "GFIX link_trace " << ltr_src << " -> " << ltr_gf
              << " (fixer's own links " << WilsonLoops<Gimpl>::linkTrace(Uw) << ")"
              << " transform projection |dg|/|g| " << dx << " links vs fixer's |dU|/|U| " << dw << std::endl;
    std::cout << GridLogMessage << std::setprecision(12) << "CHECK gauge_invariance plaquette " << plaq_src << " -> "
              << plaq_gf << " diff " << plaq_gf - plaq_src << (std::fabs(plaq_gf - plaq_src) < 1e-10 ? " PASS" : " FAIL")
              << std::endl;
    std::ostringstream o;
    o << "Landau gauge fixed (Fourier SD, alpha " << alpha << ", tol " << tol << ", maxiter " << maxiter
      << "), link trace " << ltr_src << " -> " << ltr_gf;
    gfix_note = o.str();
    stamp("gauge fix");
  }
  LatticeComplex site6_s(gS);
  auto prof_s = planeProfiles(Us, site6_s);

  // ---- 3. write the source raw ------------------------------------------------------------
  {
    // MPI-IO does not truncate: a longer file left by an earlier run would fail the size check.
    if (gS->IsBoss()) {
      const int fd = open(raw_src.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
      GRID_ASSERT(fd >= 0);
      close(fd);
    }
    gS->Barrier();
    uint32_t nc, sa, sb;
    BinaryIO::writeLatticeObject<vLorentzColourMatrixD, SiteObj>(
        Us, raw_src, GaugeSimpleUnmunger<SiteObj, SiteObj>(), 0, std::string("IEEE64BIG"), nc, sa, sb);
  }
  stamp("write source raw");

  // ---- 4. pad ----------------------------------------------------------------------------
  padRawFile(gS, raw_src, L, raw_dst, Lp);
  stamp("pad raw");

  // ---- 5. read the padded field, check, write ILDG --------------------------------------
  GridCartesian *gT = SpaceTimeGrid::makeFourDimGrid(Lp, GridDefaultSimd(Nd, vComplex::Nsimd()), GridDefaultMpi());
  LatticeGaugeField Ut(gT);
  {
    uint32_t nc, sa, sb;
    BinaryIO::readLatticeObject<vLorentzColourMatrixD, SiteObj>(
        Ut, raw_dst, GaugeSimpleMunger<SiteObj, SiteObj>(), 0, std::string("IEEE64BIG"), nc, sa, sb);
  }
  stamp("read padded raw");
  const RealD plaq_t = WilsonLoops<Gimpl>::avgPlaquette(Ut);
  const RealD ltr_t = WilsonLoops<Gimpl>::linkTrace(Ut);
  LatticeComplex site6_t(gT);
  auto prof_t = planeProfiles(Ut, site6_t);
  const RealD plaq_box = boxPlaquette(site6_t, L);
  const RealD plaq_ref = gfix ? WilsonLoops<Gimpl>::avgPlaquette(Us) : plaq_src;
  std::cout << GridLogMessage << std::setprecision(12) << "TARGET plaquette " << plaq_t << " link_trace " << ltr_t << std::endl;
  std::cout << GridLogMessage << std::setprecision(12) << "CHECK box plaquette " << plaq_box << " source " << plaq_ref
            << " diff " << plaq_box - plaq_ref << (std::fabs(plaq_box - plaq_ref) < 1e-12 ? " PASS" : " FAIL") << std::endl;

  std::ofstream pf;
  if (gT->IsBoss()) pf.open(profile);
  printProfiles("source", prof_s, L, gT->IsBoss() ? &pf : nullptr);
  printProfiles("target", prof_t, L, gT->IsBoss() ? &pf : nullptr);
  if (gT->IsBoss()) pf.close();

  {
    std::ostringstream o;
    o << "periodic padding of " << src << " (" << dimsStr(L) << ") to " << dimsStr(Lp)
      << ": U'(x) = U(x mod L), seams at x_d = L'_d - 1; " << gfix_note;
    if (!desc.empty()) o << "; " << desc;
    const std::string lfn = out.substr(out.find_last_of('/') + 1);
    IldgWriter W(gT->IsBoss());
    W.open(out);
    W.writeConfiguration(Ut, seq, lfn, o.str());
    W.close();
  }
  stamp("write ILDG");

  // ---- 6. read back -----------------------------------------------------------------------
  {
    LatticeGaugeField Ur(gT);
    readConfig(out, Ur);
    const RealD plaq_r = WilsonLoops<Gimpl>::avgPlaquette(Ur);
    const RealD ltr_r = WilsonLoops<Gimpl>::linkTrace(Ur);
    const RealD dn = std::sqrt(norm2(Ur - Ut) / norm2(Ut));
    std::cout << GridLogMessage << std::setprecision(12) << "CHECK readback plaquette " << plaq_r << " link_trace "
              << ltr_r << " |dU|/|U| " << dn << (dn == 0.0 ? " PASS" : " FAIL") << std::endl;
  }
  stamp("read back");
  std::cout << GridLogMessage << "pad_config done; intermediate files kept: " << raw_src << " " << raw_dst << std::endl;
  Grid_finalize();
  return 0;
}
