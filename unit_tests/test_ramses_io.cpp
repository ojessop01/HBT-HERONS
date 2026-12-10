#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "config_parser.h"
#include "halo.h"
#include "hdf5.h"
#include "io/ramses_io/ramses_io.h"
#include "mpi_wrapper.h"
#include "snapshot.h"
#include "verify.h"

namespace
{
/* Independent constants for hand-computed reference checks in tests */
constexpr double TEST_MPC_CM = 3.0856776e24;
constexpr double TEST_MSUN_G = 1.9891000e33;

void MakeDir(const std::string &path)
{
  mkdir(path.c_str(), 0755);
}

std::string Pad5(int v)
{
  std::ostringstream oss;
  oss << std::setw(5) << std::setfill('0') << v;
  return oss.str();
}

struct TestParticleRow
{
  double x, y, z;
  double vx, vy, vz;
  double mass;
  int64_t id;
  int32_t levelp;
  int8_t family;
  int8_t tag;
  double potential;
  float metallicity;
  int32_t partp;
  int16_t extra_short;
  int32_t extra_logical;
};

struct ColSpec
{
  std::string name;
  char type_code;
};

void WriteFortranRecord(FILE *fp, const void *data, int32_t nbytes, int32_t override_lead = -1,
                        int32_t override_trail = -1)
{
  int32_t lead = (override_lead >= 0) ? override_lead : nbytes;
  int32_t trail = (override_trail >= 0) ? override_trail : nbytes;
  verify(std::fwrite(&lead, sizeof(int32_t), 1, fp) == 1);
  if (nbytes > 0)
    verify(std::fwrite(data, 1, static_cast<size_t>(nbytes), fp) == static_cast<size_t>(nbytes));
  verify(std::fwrite(&trail, sizeof(int32_t), 1, fp) == 1);
}

template <typename T>
void WriteScalarRecord(FILE *fp, T val)
{
  WriteFortranRecord(fp, &val, static_cast<int32_t>(sizeof(T)));
}

void WriteInfoTxt(const std::string &path, int ncpu, int ndim, int levelmin, int levelmax, double boxlen, double time,
                  double aexp, double H0, double omega_m, double omega_l, double omega_k, double omega_b, double unit_l,
                  double unit_d, double unit_t)
{
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  verify(ofs.is_open());
  ofs << "ncpu        = " << std::setw(11) << ncpu << "\n";
  ofs << "ndim        = " << std::setw(11) << ndim << "\n";
  ofs << "levelmin    = " << std::setw(11) << levelmin << "\n";
  ofs << "levelmax    = " << std::setw(11) << levelmax << "\n";
  ofs << "ngridmax    = " << std::setw(11) << 10000 << "\n";
  ofs << "nstep_coarse= " << std::setw(11) << 42 << "\n\n";
  ofs << std::scientific << std::setprecision(15);
  ofs << "boxlen      = " << std::setw(23) << boxlen << "\n";
  ofs << "time        = " << std::setw(23) << time << "\n";
  ofs << "aexp        = " << std::setw(23) << aexp << "\n";
  ofs << "H0          = " << std::setw(23) << H0 << "\n";
  ofs << "omega_m     = " << std::setw(23) << omega_m << "\n";
  ofs << "omega_l     = " << std::setw(23) << omega_l << "\n";
  ofs << "omega_k     = " << std::setw(23) << omega_k << "\n";
  ofs << "omega_b     = " << std::setw(23) << omega_b << "\n";
  ofs << "unit_l      = " << std::setw(23) << unit_l << "\n";
  ofs << "unit_d      = " << std::setw(23) << unit_d << "\n";
  ofs << "unit_t      = " << std::setw(23) << unit_t << "\n\n";
  ofs << "ordering type= hilbert\n";
  ofs << "   DOMAIN   ind_min                 ind_max\n";
  for (int i = 1; i <= ncpu; i++)
    ofs << std::setw(8) << i << " " << 0.0 << " " << 1.0 << "\n";
}

void WriteDescriptorTxt(const std::string &path, const std::vector<ColSpec> &cols, int version = 1)
{
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  verify(ofs.is_open());
  ofs << "# version:  " << version << "\n";
  ofs << "# ivar, variable_name, variable_type\n";
  for (size_t i = 0; i < cols.size(); i++)
    ofs << std::setw(2) << (i + 1) << ", " << cols[i].name << ", " << cols[i].type_code << "\n";
}

void WritePartBinary(const std::string &path, int ncpu, int ndim, const std::vector<TestParticleRow> &rows,
                     const std::vector<ColSpec> &cols, bool int8_header = false, int seed_ints = 4,
                     bool real4_star_mass = false)
{
  FILE *fp = std::fopen(path.c_str(), "wb");
  verify(fp != nullptr);

  int64_t npart = static_cast<int64_t>(rows.size());
  if (int8_header)
  {
    WriteScalarRecord<int64_t>(fp, ncpu);
    WriteScalarRecord<int64_t>(fp, ndim);
    WriteScalarRecord<int64_t>(fp, npart);
  }
  else
  {
    WriteScalarRecord<int32_t>(fp, ncpu);
    WriteScalarRecord<int32_t>(fp, ndim);
    WriteScalarRecord<int32_t>(fp, static_cast<int32_t>(npart));
  }

  std::vector<int32_t> seed_vec(seed_ints, 12345);
  WriteFortranRecord(fp, seed_vec.data(), static_cast<int32_t>(seed_vec.size() * sizeof(int32_t)));

  if (int8_header)
    WriteScalarRecord<int64_t>(fp, 17);
  else
    WriteScalarRecord<int32_t>(fp, 17);

  if (real4_star_mass)
  {
    WriteScalarRecord<float>(fp, 0.12f);
    WriteScalarRecord<float>(fp, 0.01f);
  }
  else
  {
    WriteScalarRecord<double>(fp, 0.12);
    WriteScalarRecord<double>(fp, 0.01);
  }

  if (int8_header)
    WriteScalarRecord<int64_t>(fp, 0);
  else
    WriteScalarRecord<int32_t>(fp, 0);

  for (const ColSpec &c : cols)
  {
    auto write_real_col = [&](double (*getter)(const TestParticleRow &)) {
      if (c.type_code == 'd')
      {
        std::vector<double> buf(rows.size());
        for (size_t i = 0; i < rows.size(); i++)
          buf[i] = static_cast<double>(getter(rows[i]));
        WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(double)));
      }
      else if (c.type_code == 'f')
      {
        std::vector<float> buf(rows.size());
        for (size_t i = 0; i < rows.size(); i++)
          buf[i] = static_cast<float>(getter(rows[i]));
        WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(float)));
      }
      else
      {
        verify(false);
      }
    };

    if (c.name == "position_x")
      write_real_col([](const TestParticleRow &r) { return r.x; });
    else if (c.name == "position_y")
      write_real_col([](const TestParticleRow &r) { return r.y; });
    else if (c.name == "position_z")
      write_real_col([](const TestParticleRow &r) { return r.z; });
    else if (c.name == "velocity_x")
      write_real_col([](const TestParticleRow &r) { return r.vx; });
    else if (c.name == "velocity_y")
      write_real_col([](const TestParticleRow &r) { return r.vy; });
    else if (c.name == "velocity_z")
      write_real_col([](const TestParticleRow &r) { return r.vz; });
    else if (c.name == "mass")
      write_real_col([](const TestParticleRow &r) { return r.mass; });
    else if (c.name == "potential")
      write_real_col([](const TestParticleRow &r) { return r.potential; });
    else if (c.name == "metallicity")
      write_real_col([](const TestParticleRow &r) -> double { return r.metallicity; });
    else if (c.name == "identity")
    {
      if (c.type_code == 'q')
      {
        std::vector<int64_t> buf(rows.size());
        for (size_t i = 0; i < rows.size(); i++)
          buf[i] = rows[i].id;
        WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int64_t)));
      }
      else if (c.type_code == 'i')
      {
        std::vector<int32_t> buf(rows.size());
        for (size_t i = 0; i < rows.size(); i++)
          buf[i] = static_cast<int32_t>(rows[i].id);
        WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int32_t)));
      }
      else
      {
        verify(false);
      }
    }
    else if (c.name == "levelp")
    {
      std::vector<int32_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].levelp;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int32_t)));
    }
    else if (c.name == "partp")
    {
      std::vector<int32_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].partp;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int32_t)));
    }
    else if (c.name == "family")
    {
      std::vector<int8_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].family;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int8_t)));
    }
    else if (c.name == "tag")
    {
      std::vector<int8_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].tag;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int8_t)));
    }
    else if (c.name == "extra_short")
    {
      std::vector<int16_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].extra_short;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int16_t)));
    }
    else if (c.name == "extra_flag")
    {
      std::vector<int32_t> buf(rows.size());
      for (size_t i = 0; i < rows.size(); i++)
        buf[i] = rows[i].extra_logical;
      WriteFortranRecord(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int32_t)));
    }
    else
    {
      verify(false);
    }
  }

  std::fclose(fp);
}

TestParticleRow MakeDMRow(int64_t id, double x, double y, double z, double vx, double vy, double vz, double mass)
{
  TestParticleRow r{};
  r.x = x;
  r.y = y;
  r.z = z;
  r.vx = vx;
  r.vy = vy;
  r.vz = vz;
  r.mass = mass;
  r.id = id;
  r.levelp = 8;
  r.family = 1; // FAM_DM
  r.tag = 0;
  r.potential = -1.23;
  r.metallicity = 0.0f;
  r.partp = 0;
  r.extra_short = 7;
  r.extra_logical = 1;
  return r;
}

TestParticleRow MakeNonDMRow(int8_t family, int64_t id)
{
  TestParticleRow r{};
  /* Deliberately distinct sentinel values so any leak into DM fails checks */
  r.x = 0.999;
  r.y = 0.888;
  r.z = 0.777;
  r.vx = 99999.0;
  r.vy = -88888.0;
  r.vz = 77777.0;
  r.mass = 999.0;
  r.id = id;
  r.levelp = 12;
  r.family = family;
  r.tag = 2;
  r.potential = -99.0;
  r.metallicity = 0.02f;
  r.partp = 3;
  r.extra_short = -4;
  r.extra_logical = 0;
  return r;
}

void ResetBaseConfig(const std::string &snap_path, const std::string &halo_path, const std::string &sub_path,
                     double box_size)
{
  HBTConfig = Parameter_t();
  HBTConfig.SnapshotPath = snap_path;
  HBTConfig.HaloPath = halo_path;
  HBTConfig.SubhaloPath = sub_path;
  HBTConfig.SnapshotFormat = "ramses";
  HBTConfig.GroupFileFormat = "membership_hdf5";
  HBTConfig.GroupFileNamePattern = "fof_{snapshot:5}.hdf5";
  HBTConfig.MinSnapshotIndex = 0;
  HBTConfig.MaxSnapshotIndex = 10;
  HBTConfig.BoxSize = static_cast<HBTReal>(box_size);
  HBTConfig.BoxHalf = HBTConfig.BoxSize / static_cast<HBTReal>(2.0);
  HBTConfig.SofteningHalo = static_cast<HBTReal>(0.005);
  HBTConfig.PeriodicBoundaryOn = true;
  HBTConfig.MaxConcurrentIO = 2;
}

std::map<HBTInt, Particle_t> GatherAllParticlesToAllRanks(MpiWorker_t &world, const ParticleSnapshot_t &snap)
{
  int nprocs = world.size();
  int local_n = static_cast<int>(snap.Particles.size());
  std::vector<int> counts(nprocs, 0), displs(nprocs, 0);
  MPI_Allgather(&local_n, 1, MPI_INT, counts.data(), 1, MPI_INT, world.Communicator);
  int total = 0;
  for (int r = 0; r < nprocs; r++)
  {
    displs[r] = total;
    total += counts[r];
  }

  MPI_Datatype ptype;
  Particle_t().create_MPI_type(ptype);
  std::vector<Particle_t> all(total);
  Particle_t dummy{};
  const void *sbuf = snap.Particles.empty() ? static_cast<const void *>(&dummy) : snap.Particles.data();
  void *rbuf = all.empty() ? static_cast<void *>(&dummy) : all.data();
  MPI_Allgatherv(sbuf, local_n, ptype, rbuf, counts.data(), displs.data(), ptype, world.Communicator);
  MPI_Type_free(&ptype);

  std::map<HBTInt, Particle_t> by_id;
  for (const auto &p : all)
  {
    auto ins = by_id.emplace(p.Id, p);
    verify(ins.second); // Every DM ID must appear at most once globally
  }
  return by_id;
}

/* -------------------------------------------------------------------------- */
/* 1. Worked unit check, velocity aexp!=1 check, mixed masses, box edge wrap,  */
/*    DM family filter (colliding star IDs + negative tracers), reordered     */
/*    descriptor with extra columns, empty/DM-free files, and stale Hz check. */
/* -------------------------------------------------------------------------- */
void TestUnitsFilterDescriptorAndEdgeWrapping(MpiWorker_t &world, const std::string &base_dir)
{
  const std::string snap_dir = base_dir + "/snap_units";
  const std::string out1 = snap_dir + "/output_00001";
  const std::string out2 = snap_dir + "/output_00002";

  /* Worked check parameters from specification:
   * unit_l = 0.489860960534801E+26, aexp = 0.317506249217223,
   * H0 = 67.7699966430664, boxlen = 1.0 -> 50.0 Mpc = 33.885 Mpc/h.
   */
  const double unit_l = 0.489860960534801e26;
  const double aexp = 0.317506249217223;
  const double H0 = 67.7699966430664;
  const double h = H0 / 100.0;
  const double omega_m = 0.307115;
  const double omega_l = 0.692885;
  const double omega_k = 0.0;
  const double omega_b = 0.0482519;
  const double rhoc = 1.88e-29;
  const double unit_d = omega_m * rhoc * h * h / (aexp * aexp * aexp);
  const double unit_t = aexp * aexp / (H0 * 1.0e5 / TEST_MPC_CM);
  /* With RAMSES Mpc2cm = 3.0856776e24 cm, unit_l / aexp / Mpc2cm == 50.0 Mpc to ~1e-11.
   * Because H0 = 67.7699966430664 is single-precision float(67.77), 50.0 * (H0/100) is
   * 33.88499832... Mpc/h (differing from 50 * 0.6777 = 33.885 by 1.68e-6). */
  const double expected_box_mpch = 1.0 * unit_l / aexp / TEST_MPC_CM * h;
  verify(std::abs((expected_box_mpch / h) - 50.0) < 1.0e-9);
  verify(std::abs(expected_box_mpch - 33.885) < 5.0e-6);

  /* Reordered descriptor with extra columns (?, h, f, d, i, b) */
  std::vector<ColSpec> reordered_cols = {
    {"extra_flag", '?'},  {"family", 'b'},      {"potential", 'd'},  {"velocity_z", 'd'},
    {"identity", 'q'},    {"extra_short", 'h'}, {"mass", 'd'},       {"position_y", 'd'},
    {"metallicity", 'f'}, {"velocity_x", 'd'},  {"levelp", 'i'},     {"position_z", 'd'},
    {"tag", 'b'},         {"partp", 'i'},       {"position_x", 'd'}, {"velocity_y", 'd'},
  };

  /* 7 files (> 4 ranks):
   *   file 1: empty (0 particles)
   *   file 2: stars and tracers ONLY (no DM!), star IDs collide with DM IDs 1..6
   *   files 3..7: mixed DM, colliding stars, negative-family tracers, debris with negative IDs
   */
  const int ncpu = 7;

  /* Hand-computed test DM particles (IDs 1..6, plus 5000000000 > INT32_MAX when HBT_INT8) */
#ifdef HBT_INT8
  const int64_t big_id = 5000000007LL;
#else
  const int64_t big_id = 1000007LL;
#endif

  if (world.rank() == 0)
  {
    MakeDir(snap_dir);
    MakeDir(out1);
    MakeDir(out2);

    WriteInfoTxt(out1 + "/info_00001.txt", ncpu, 3, 7, 15, 1.0, -1.5, aexp, H0, omega_m, omega_l, omega_k, omega_b,
                 unit_l, unit_d, unit_t);
    WriteDescriptorTxt(out1 + "/part_file_descriptor.txt", reordered_cols, 1);

    /* File 1: empty */
    WritePartBinary(out1 + "/part_00001.out00001", ncpu, 3, {}, reordered_cols, false, 4, false);

    /* File 2: non-DM only, colliding IDs 1..6 and negative tracer families */
    std::vector<TestParticleRow> f2 = {
      MakeNonDMRow(2, 1),   // FAM_STAR colliding with DM id 1
      MakeNonDMRow(2, 2),   // FAM_STAR colliding with DM id 2
      MakeNonDMRow(0, 3),   // FAM_TRACER_GAS
      MakeNonDMRow(-1, 4),  // FAM_TRACER_DM
      MakeNonDMRow(-2, 5),  // FAM_TRACER_STAR
      MakeNonDMRow(-3, 6),  // FAM_TRACER_CLOUD
      MakeNonDMRow(4, -10), // FAM_DEBRIS with negative ID
      MakeNonDMRow(127, 1), // FAM_UNDEF
    };
    WritePartBinary(out1 + "/part_00001.out00002", ncpu, 3, f2, reordered_cols, true, 8, true);

    /* File 3: interior DM particles with distinct velocities & mixed zoom masses + colliding stars */
    std::vector<TestParticleRow> f3 = {
      MakeNonDMRow(2, 3),      MakeDMRow(1, 0.25, 0.50, 0.75, 0.125, -0.250, 0.375, 1.0e-5),
      MakeNonDMRow(-2, 1),     MakeDMRow(2, 0.10, 0.20, 0.30, -0.500, 0.625, -0.125, 8.0e-5), // 8x coarser zoom mass!
      MakeNonDMRow(2, big_id), MakeDMRow(big_id, 0.40, 0.60, 0.80, 0.050, 0.100, -0.200, 2.3e-5),
    };
    WritePartBinary(out1 + "/part_00001.out00003", ncpu, 3, f3, reordered_cols, false, 8, false);

    /* File 4: positions right AT and NEAR the periodic box edges!
     *   id 3: x_code = 0.0, y_code = 1.0 (exact upper edge -> wraps to 0),
     *         z_code = 1.0 - 1e-12 (rounds up to BoxSize in float -> must wrap to 0 < BoxSize!)
     *   id 4: x_code = -1e-12 (slightly negative ghost zone -> wraps into [0, BoxSize), strictly < BoxSize!),
     *         y_code = 1.0 - 1e-4 (near upper edge, stays < BoxSize), z_code = 0.5
     */
    std::vector<TestParticleRow> f4 = {
      MakeDMRow(3, 0.0, 1.0, 1.0 - 1.0e-12, 0.01, 0.02, 0.03, 1.5e-5),
      MakeDMRow(4, -1.0e-12, 1.0 - 1.0e-4, 0.5, -0.01, -0.02, -0.03, 3.0e-5),
      MakeNonDMRow(2, 4),
    };
    WritePartBinary(out1 + "/part_00001.out00004", ncpu, 3, f4, reordered_cols, true, 16, false);

    /* File 5: empty */
    WritePartBinary(out1 + "/part_00001.out00005", ncpu, 3, {}, reordered_cols, false, 4, false);

    /* File 6: DM id 5 + tracers */
    std::vector<TestParticleRow> f6 = {
      MakeNonDMRow(-4, 5),
      MakeDMRow(5, 0.33, 0.44, 0.55, 0.22, -0.33, 0.44, 6.4e-4),
    };
    WritePartBinary(out1 + "/part_00001.out00006", ncpu, 3, f6, reordered_cols, false, 4, false);

    /* File 7: DM id 6 (0 allowed too: test id = 0!) */
    std::vector<TestParticleRow> f7 = {
      MakeDMRow(0, 0.15, 0.25, 0.35, 0.11, 0.22, 0.33, 1.2e-5),
      MakeNonDMRow(2, 0),
    };
    WritePartBinary(out1 + "/part_00001.out00007", ncpu, 3, f7, reordered_cols, false, 4, false);

    /* Output 2 at a DIFFERENT scale factor aexp2 = 0.75 with 2 files (< 4 ranks!)
     * and 4-byte 'i' identity + 4-byte 'f' positions/velocities/mass to test both
     * more ranks than files AND non-stale Cosmology.Hz!
     */
    const double aexp2 = 0.75;
    const double unit_l2 = aexp2 * 33.885 * TEST_MPC_CM / h;
    const double unit_d2 = omega_m * rhoc * h * h / (aexp2 * aexp2 * aexp2);
    const double unit_t2 = aexp2 * aexp2 / (H0 * 1.0e5 / TEST_MPC_CM);
    std::vector<ColSpec> cols_4byte = {
      {"position_x", 'f'}, {"position_y", 'f'}, {"position_z", 'f'}, {"velocity_x", 'f'}, {"velocity_y", 'f'},
      {"velocity_z", 'f'}, {"mass", 'f'},       {"identity", 'i'},   {"family", 'b'},
    };
    WriteInfoTxt(out2 + "/info_00002.txt", 2, 3, 7, 15, 1.0, -0.4, aexp2, H0, omega_m, omega_l, omega_k, omega_b,
                 unit_l2, unit_d2, unit_t2);
    WriteDescriptorTxt(out2 + "/part_file_descriptor.txt", cols_4byte, 1);
    WritePartBinary(out2 + "/part_00002.out00001", 2, 3,
                    {MakeDMRow(10, 0.2, 0.3, 0.4, 0.5, -0.25, 0.125, 2.0e-5), MakeNonDMRow(2, 10)}, cols_4byte);
    WritePartBinary(out2 + "/part_00002.out00002", 2, 3, {}, cols_4byte);
  }
  MPI_Barrier(world.Communicator);

  /* First verify that the rounded 33.885 Mpc/h box size is accepted within tolerance,
   * and every wrapped particle still satisfies 0 <= x < BoxSize: */
  {
    ResetBaseConfig(snap_dir, snap_dir, snap_dir, 33.885);
    ParticleSnapshot_t snap_round(world, 1);
    verify(snap_round.NumberOfParticlesOnAllNodes == 7);
    auto gathered_round = GatherAllParticlesToAllRanks(world, snap_round);
    for (const auto &kv : gathered_round)
    {
      for (int d = 0; d < 3; d++)
      {
        verify(kv.second.ComovingPosition[d] >= static_cast<HBTReal>(0.0));
        verify(kv.second.ComovingPosition[d] < HBTConfig.BoxSize);
      }
    }
  }

  /* Now set BoxSize to expected_box_mpch so x_code = 1.0 lands on the exact upper box edge
   * in both float (HBT_REAL8=OFF) and double (HBT_REAL8=ON): */
  ResetBaseConfig(snap_dir, snap_dir, snap_dir, expected_box_mpch);

  ParticleSnapshot_t snap;
  snap.Load(world, 1);

  verify(snap.NumberOfParticlesOnAllNodes == 7);
  auto gathered = GatherAllParticlesToAllRanks(world, snap);
  verify(gathered.size() == 7);

  /* Hand-computed unit conversion factors */
  const double len_fac = unit_l / aexp / TEST_MPC_CM * h; // == 33.885 Mpc/h
  const double vel_fac = unit_l / unit_t / 1.0e5;         // physical peculiar km/s (NO a or sqrt(a)!)
  const double mass_fac = (unit_d * unit_l * unit_l * unit_l / TEST_MSUN_G * h) / 1.0e10;

  const double rtol = (sizeof(HBTReal) == 8) ? 1.0e-12 : 1.0e-6;

  /* Verify ID 1 against hand-computed position, physical peculiar velocity, and mass */
  {
    const Particle_t &p1 = gathered.at(1);
    verify(std::abs(p1.ComovingPosition[0] - 0.25 * len_fac) <= rtol * 33.885);
    verify(std::abs(p1.ComovingPosition[1] - 0.50 * len_fac) <= rtol * 33.885);
    verify(std::abs(p1.ComovingPosition[2] - 0.75 * len_fac) <= rtol * 33.885);

    /* At aexp = 0.317506 != 1, a stray factor of a (0.3175) or sqrt(a) (0.5635) fails by >40%! */
    verify(std::abs(p1.PhysicalVelocity[0] - 0.125 * vel_fac) <= 1.0e-5 * std::abs(0.125 * vel_fac));
    verify(std::abs(p1.PhysicalVelocity[1] - (-0.250 * vel_fac)) <= 1.0e-5 * std::abs(0.250 * vel_fac));
    verify(std::abs(p1.PhysicalVelocity[2] - 0.375 * vel_fac) <= 1.0e-5 * std::abs(0.375 * vel_fac));

    verify(std::abs(p1.Mass - 1.0e-5 * mass_fac) <= 1.0e-5 * (1.0e-5 * mass_fac));
#ifndef DM_ONLY
    verify(p1.Type == TypeDM);
#ifdef HAS_THERMAL_ENERGY
    verify(p1.InternalEnergy == static_cast<HBTReal>(0.0));
#endif
#endif
  }

  /* Verify mixed particle masses (ID 2 has exactly 8x the mass of ID 1) */
  {
    const Particle_t &p1 = gathered.at(1);
    const Particle_t &p2 = gathered.at(2);
    verify(std::abs(static_cast<double>(p2.Mass) / static_cast<double>(p1.Mass) - 8.0) < 1.0e-5);
    verify(gathered.count(big_id) == 1);
  }

  /* Verify periodic wrapping AT and NEAR BoxSize: every coordinate must satisfy 0 <= x < BoxSize */
  for (const auto &kv : gathered)
  {
    for (int d = 0; d < 3; d++)
    {
      verify(kv.second.ComovingPosition[d] >= static_cast<HBTReal>(0.0));
      verify(kv.second.ComovingPosition[d] < HBTConfig.BoxSize);
    }
  }
  {
    const Particle_t &p3 = gathered.at(3);
    verify(p3.ComovingPosition[0] == static_cast<HBTReal>(0.0));
    verify(p3.ComovingPosition[1] == static_cast<HBTReal>(0.0)); // x_code = 1.0 wrapped to 0
    const Particle_t &p4 = gathered.at(4);
    verify(std::abs(p4.ComovingPosition[1] - (1.0 - 1.0e-4) * len_fac) <= 1.0e-5 * 33.885);
  }

  /* Verify Cosmology and Hz at snapshot 1, then load snapshot 2 into the SAME
   * ParticleSnapshot_t to confirm Hz is recomputed (not stale from snapshot 1)
   * AND that 2 files across 4 MPI ranks (more ranks than files) works!
   */
  double expected_Hz1 =
    100.0 * std::sqrt(omega_m / (aexp * aexp * aexp) + (1.0 - omega_m - omega_l) / (aexp * aexp) + omega_l);
  verify(std::abs(snap.Cosmology.Hz - expected_Hz1) < 1.0e-4 * expected_Hz1);

  snap.Load(world, 2);
  verify(snap.NumberOfParticlesOnAllNodes == 1);
  const double aexp2 = 0.75;
  double expected_Hz2 =
    100.0 * std::sqrt(omega_m / (aexp2 * aexp2 * aexp2) + (1.0 - omega_m - omega_l) / (aexp2 * aexp2) + omega_l);
  verify(std::abs(expected_Hz2 - expected_Hz1) > 20.0);
  verify(std::abs(snap.Cosmology.Hz - expected_Hz2) < 1.0e-4 * expected_Hz2);

  /* Also verify custom non-default config units (LengthInMpch=0.1, VelInKmS=10, MassInMsunh=1e8) */
  ResetBaseConfig(snap_dir, snap_dir, snap_dir, 338.85);
  HBTConfig.LengthInMpch = static_cast<HBTReal>(0.1);
  HBTConfig.VelInKmS = static_cast<HBTReal>(10.0);
  HBTConfig.MassInMsunh = static_cast<HBTReal>(1.0e8);
  ParticleSnapshot_t snap_custom(world, 1);
  auto gathered_custom = GatherAllParticlesToAllRanks(world, snap_custom);
  verify(std::abs(gathered_custom.at(1).ComovingPosition[0] - 0.25 * (len_fac / 0.1)) <= rtol * 338.85);
  verify(std::abs(gathered_custom.at(1).PhysicalVelocity[0] - 0.125 * vel_fac / 10.0) <=
         1.0e-5 * std::abs(0.125 * vel_fac / 10.0));
  verify(std::abs(gathered_custom.at(1).Mass - 1.0e-5 * mass_fac * 100.0) <= 1.0e-5 * (1.0e-5 * mass_fac * 100.0));

  /* Verify SnapshotIdList and SnapshotNameList support */
  {
    ResetBaseConfig(snap_dir, snap_dir, snap_dir, 33.885);
    HBTConfig.MaxSnapshotIndex = 1;
    HBTConfig.SnapshotIdList = {1, 2};
    ParticleSnapshot_t snap_idlist(world, 0);
    verify(snap_idlist.GetSnapshotId() == 1);
    verify(snap_idlist.NumberOfParticlesOnAllNodes == 7);

    ResetBaseConfig(snap_dir, snap_dir, snap_dir, 33.885);
    HBTConfig.MaxSnapshotIndex = 1;
    HBTConfig.SnapshotNameList = {"output_00001", "output_00002"};
    ParticleSnapshot_t snap_namelist(world, 1);
    verify(snap_namelist.NumberOfParticlesOnAllNodes == 1);
  }

  /* Verify precision warning threshold helper */
  {
    double ulp = 0.0, cell = 0.0;
    bool warn_coarse = RamsesIO::CheckFloatPrecisionWarningNeeded(33.885, 12, ulp, cell);
    verify(!warn_coarse);
    bool warn_deep = RamsesIO::CheckFloatPrecisionWarningNeeded(33.885, 24, ulp, cell);
#ifdef HBT_REAL8
    verify(!warn_deep);
#else
    verify(warn_deep);
#endif
  }
}

/* -------------------------------------------------------------------------- */
/* 2. Snapshot reader error tests across MPI ranks (must fail cleanly on all  */
/*    ranks with informative messages, never hanging in any collective).      */
/* -------------------------------------------------------------------------- */
template <typename Fn>
void VerifyThrowsContaining(Fn &&fn, const std::string &substr1, const std::string &substr2 = "")
{
  bool caught = false;
  try
  {
    fn();
  }
  catch (const std::exception &e)
  {
    caught = true;
    std::string msg = e.what();
    verify(msg.find(substr1) != std::string::npos);
    if (!substr2.empty())
      verify(msg.find(substr2) != std::string::npos);
  }
  verify(caught);
}

void TestSnapshotErrorHandling(MpiWorker_t &world, const std::string &base_dir)
{
  const std::string err_dir = base_dir + "/snap_errors";
  const double aexp = 0.5, H0 = 70.0, h = 0.7;
  const double unit_l = aexp * 20.0 * TEST_MPC_CM / h;
  const double unit_d = 0.3 * 1.88e-29 * h * h / (aexp * aexp * aexp);
  const double unit_t = aexp * aexp / (H0 * 1.0e5 / TEST_MPC_CM);

  std::vector<ColSpec> std_cols = {
    {"position_x", 'd'}, {"position_y", 'd'}, {"position_z", 'd'}, {"velocity_x", 'd'}, {"velocity_y", 'd'},
    {"velocity_z", 'd'}, {"mass", 'd'},       {"identity", 'q'},   {"family", 'b'},
  };

  if (world.rank() == 0)
  {
    MakeDir(err_dir);

    /* Case 1 (output_00001): Bad record marker in file 4 (read by a non-root rank when np=4!) */
    {
      std::string d = err_dir + "/output_00001";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00001.txt", 4, 3, 5, 10, 1.0, -1.0, aexp, H0, 0.3, 0.7, 0.0, 0.045, unit_l, unit_d,
                   unit_t);
      WriteDescriptorTxt(d + "/part_file_descriptor.txt", std_cols, 1);
      for (int c = 1; c <= 3; c++)
        WritePartBinary(d + "/part_00001.out" + Pad5(c), 4, 3, {MakeDMRow(c, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4)}, std_cols);

      /* Corrupt trailing marker of velocity_y in file 4 */
      std::string p4 = d + "/part_00001.out00004";
      WritePartBinary(p4, 4, 3, {MakeDMRow(4, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4)}, std_cols);
      FILE *fp = std::fopen(p4.c_str(), "r+b");
      verify(fp != nullptr);
      /* Header = 5*(4+4+4) + (4+16+4) + 2*(4+8+4) = 116 bytes. Each double col of 1 part = 4+8+4 = 16 bytes.
       * Cols 0..3 = 64 bytes -> col 4 (velocity_y) starts at 180, trailing marker at 180+4+8 = 192. */
      verify(std::fseek(fp, 192, SEEK_SET) == 0);
      int32_t bad_trail = 999;
      verify(std::fwrite(&bad_trail, sizeof(int32_t), 1, fp) == 1);
      std::fclose(fp);
    }

    /* Case 2 (output_00002): Truncated file on file 3 */
    {
      std::string d = err_dir + "/output_00002";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00002.txt", 4, 3, 5, 10, 1.0, -1.0, aexp, H0, 0.3, 0.7, 0.0, 0.045, unit_l, unit_d,
                   unit_t);
      WriteDescriptorTxt(d + "/part_file_descriptor.txt", std_cols, 1);
      for (int c = 1; c <= 4; c++)
        WritePartBinary(
          d + "/part_00002.out" + Pad5(c), 4, 3,
          {MakeDMRow(c * 10, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4), MakeDMRow(c * 10 + 1, 0.2, 0.3, 0.4, 0, 0, 0, 1e-4)},
          std_cols);
      /* Truncate file 3 mid-way through mass column */
      std::string p3 = d + "/part_00002.out00003";
      FILE *in = std::fopen(p3.c_str(), "rb");
      verify(in != nullptr);
      std::vector<char> bytes(220);
      size_t got = std::fread(bytes.data(), 1, bytes.size(), in);
      std::fclose(in);
      FILE *out = std::fopen(p3.c_str(), "wb");
      verify(out != nullptr);
      verify(std::fwrite(bytes.data(), 1, got, out) == got);
      std::fclose(out);
    }

    /* Case 3 (output_00003): Missing 'family' column in part_file_descriptor.txt */
    {
      std::string d = err_dir + "/output_00003";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00003.txt", 1, 3, 5, 10, 1.0, -1.0, aexp, H0, 0.3, 0.7, 0.0, 0.045, unit_l, unit_d,
                   unit_t);
      std::vector<ColSpec> no_fam = {
        {"position_x", 'd'}, {"position_y", 'd'}, {"position_z", 'd'}, {"velocity_x", 'd'},
        {"velocity_y", 'd'}, {"velocity_z", 'd'}, {"mass", 'd'},       {"identity", 'q'},
      };
      WriteDescriptorTxt(d + "/part_file_descriptor.txt", no_fam, 1);
      WritePartBinary(d + "/part_00003.out00001", 1, 3, {MakeDMRow(1, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4)}, no_fam);
    }

    /* Case 4 (output_00004): Missing part_file_descriptor.txt altogether */
    {
      std::string d = err_dir + "/output_00004";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00004.txt", 1, 3, 5, 10, 1.0, -1.0, aexp, H0, 0.3, 0.7, 0.0, 0.045, unit_l, unit_d,
                   unit_t);
    }

    /* Case 5 (output_00005): Non-cosmological run (cosmo=.false. defaults H0=1, aexp=1, omega_m=1, omega_l=0) */
    {
      std::string d = err_dir + "/output_00005";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00005.txt", 1, 3, 5, 10, 20.0, 0.5, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 3.0856776e24 * 100.0,
                   1.0e-26, 1.0e15);
      WriteDescriptorTxt(d + "/part_file_descriptor.txt", std_cols, 1);
      WritePartBinary(d + "/part_00005.out00001", 1, 3, {MakeDMRow(1, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4)}, std_cols);
    }

    /* Case 6 (output_00006): BoxSize mismatch */
    {
      std::string d = err_dir + "/output_00006";
      MakeDir(d);
      WriteInfoTxt(d + "/info_00006.txt", 1, 3, 5, 10, 1.0, -1.0, aexp, H0, 0.3, 0.7, 0.0, 0.045, unit_l, unit_d,
                   unit_t);
      WriteDescriptorTxt(d + "/part_file_descriptor.txt", std_cols, 1);
      WritePartBinary(d + "/part_00006.out00001", 1, 3, {MakeDMRow(1, 0.1, 0.2, 0.3, 0, 0, 0, 1e-4)}, std_cols);
    }
  }
  MPI_Barrier(world.Communicator);

  ResetBaseConfig(err_dir, err_dir, err_dir, 20.0);

  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 1);
    },
    "part_00001.out00004", "velocity_y");

  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 2);
    },
    "part_00002.out00003", "Truncated");

  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 3);
    },
    "part_file_descriptor.txt", "family");

  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 4);
    },
    "part_file_descriptor.txt");

  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 5);
    },
    "Non-cosmological");

  ResetBaseConfig(err_dir, err_dir, err_dir, 50.0); // Wrong BoxSize (file is 20.0 Mpc/h)
  VerifyThrowsContaining(
    [&]() {
      ParticleSnapshot_t s;
      s.Load(world, 6);
    },
    "box size mismatch");
}

/* -------------------------------------------------------------------------- */
/* 3. Config parser test: SnapshotFileBase is optional for SnapshotFormat ramses */
/* -------------------------------------------------------------------------- */
void TestConfigParserForRamses(MpiWorker_t &world, const std::string &base_dir)
{
  if (world.rank() == 0)
  {
    std::string cfg_path = base_dir + "/ramses_test.conf";
    std::ofstream ofs(cfg_path, std::ios::out | std::ios::trunc);
    verify(ofs.is_open());
    ofs << "SnapshotPath " << base_dir << "\n";
    ofs << "HaloPath " << base_dir << "\n";
    ofs << "SubhaloPath " << base_dir << "\n";
    /* Deliberately omit SnapshotFileBase: must succeed for SnapshotFormat ramses */
    ofs << "SnapshotFormat ramses\n";
    ofs << "GroupFileFormat membership_hdf5\n";
    ofs << "GroupFileNamePattern fof_{snapshot:5}.hdf5\n";
    ofs << "MaxSnapshotIndex 2\n";
    ofs << "BoxSize 20.0\n";
    ofs << "SofteningHalo 0.005\n";
    ofs.close();

    Parameter_t parsed;
    parsed.ParseConfigFile(cfg_path.c_str());
    verify(parsed.SnapshotFormat == "ramses");
    verify(parsed.GroupFileFormat == "membership_hdf5");
    verify(parsed.GroupFileNamePattern == "fof_{snapshot:5}.hdf5");
    verify(parsed.GroupLoadedFullParticle == true);
    verify(parsed.ParticlesSplit == 0);
  }
  MPI_Barrier(world.Communicator);
}

} // namespace

int main(int argc, char *argv[])
{
  MPI_Init(&argc, &argv);
  MpiWorker_t world(MPI_COMM_WORLD);

  std::string base_dir;
  if (argc > 1)
  {
    base_dir = argv[1];
  }
  else
  {
    std::string exe_path = (argc > 0 && argv[0] != nullptr) ? std::string(argv[0]) : std::string("");
    size_t slash = exe_path.find_last_of('/');
    base_dir = (slash != std::string::npos) ? (exe_path.substr(0, slash) + "/ramses_unit_test_data")
                                            : std::string("./ramses_unit_test_data");
  }
  if (world.rank() == 0)
    MakeDir(base_dir);
  MPI_Barrier(world.Communicator);

  TestUnitsFilterDescriptorAndEdgeWrapping(world, base_dir);
  TestSnapshotErrorHandling(world, base_dir);
  TestConfigParserForRamses(world, base_dir);

  MPI_Finalize();
  return 0;
}
