#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <vector>

#include "hdf5.h"
#include "verify.h"

namespace
{
constexpr double E2E_MPC_CM = 3.0856776e24;
constexpr double E2E_MSUN_G = 1.9891000e33;

void MakeDir(const std::string &p)
{
  mkdir(p.c_str(), 0755);
}

std::string Pad5(int n)
{
  std::ostringstream oss;
  oss << std::setw(5) << std::setfill('0') << n;
  return oss.str();
}

std::string Pad3(int n)
{
  std::ostringstream oss;
  oss << std::setw(3) << std::setfill('0') << n;
  return oss.str();
}

struct RawPart
{
  double x, y, z;
  double vx, vy, vz;
  double mass;
  int64_t id;
  int32_t levelp;
  int8_t family;
  int8_t tag;
  double potential;
};

struct ColDef
{
  std::string name;
  char code;
};

void WriteRec(FILE *fp, const void *buf, int32_t bytes)
{
  verify(std::fwrite(&bytes, sizeof(int32_t), 1, fp) == 1);
  if (bytes > 0)
    verify(std::fwrite(buf, 1, static_cast<size_t>(bytes), fp) == static_cast<size_t>(bytes));
  verify(std::fwrite(&bytes, sizeof(int32_t), 1, fp) == 1);
}

template <typename T>
void WriteScalar(FILE *fp, T v)
{
  WriteRec(fp, &v, static_cast<int32_t>(sizeof(T)));
}

void WriteInfo(const std::string &path, int ncpu, double aexp, double H0, double omega_m, double omega_l, double unit_l,
               double unit_d, double unit_t)
{
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  verify(ofs.is_open());
  ofs << "ncpu        = " << std::setw(11) << ncpu << "\n";
  ofs << "ndim        = " << std::setw(11) << 3 << "\n";
  ofs << "levelmin    = " << std::setw(11) << 6 << "\n";
  ofs << "levelmax    = " << std::setw(11) << 13 << "\n";
  ofs << "ngridmax    = " << std::setw(11) << 10000 << "\n";
  ofs << "nstep_coarse= " << std::setw(11) << 10 << "\n\n";
  ofs << std::scientific << std::setprecision(15);
  ofs << "boxlen      = " << std::setw(23) << 1.0 << "\n";
  ofs << "time        = " << std::setw(23) << -1.0 << "\n";
  ofs << "aexp        = " << std::setw(23) << aexp << "\n";
  ofs << "H0          = " << std::setw(23) << H0 << "\n";
  ofs << "omega_m     = " << std::setw(23) << omega_m << "\n";
  ofs << "omega_l     = " << std::setw(23) << omega_l << "\n";
  ofs << "omega_k     = " << std::setw(23) << 0.0 << "\n";
  ofs << "omega_b     = " << std::setw(23) << 0.045 << "\n";
  ofs << "unit_l      = " << std::setw(23) << unit_l << "\n";
  ofs << "unit_d      = " << std::setw(23) << unit_d << "\n";
  ofs << "unit_t      = " << std::setw(23) << unit_t << "\n\n";
  ofs << "ordering type= hilbert\n";
}

void WriteDesc(const std::string &path, const std::vector<ColDef> &cols)
{
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  verify(ofs.is_open());
  ofs << "# version:  1\n";
  ofs << "# ivar, variable_name, variable_type\n";
  for (size_t i = 0; i < cols.size(); i++)
    ofs << std::setw(2) << (i + 1) << ", " << cols[i].name << ", " << cols[i].code << "\n";
}

void WritePartOut(const std::string &path, int ncpu, const std::vector<RawPart> &parts, const std::vector<ColDef> &cols,
                  int seed_len)
{
  FILE *fp = std::fopen(path.c_str(), "wb");
  verify(fp != nullptr);

  WriteScalar<int32_t>(fp, ncpu);
  WriteScalar<int32_t>(fp, 3);
  WriteScalar<int32_t>(fp, static_cast<int32_t>(parts.size()));
  std::vector<int32_t> seeds(seed_len, 77);
  WriteRec(fp, seeds.data(), static_cast<int32_t>(seeds.size() * sizeof(int32_t)));
  WriteScalar<int32_t>(fp, 80);
  WriteScalar<double>(fp, 0.05);
  WriteScalar<double>(fp, 0.001);
  WriteScalar<int32_t>(fp, 0);

  for (const auto &c : cols)
  {
    if (c.name == "position_x" || c.name == "position_y" || c.name == "position_z" || c.name == "velocity_x" ||
        c.name == "velocity_y" || c.name == "velocity_z" || c.name == "mass" || c.name == "potential")
    {
      std::vector<double> buf(parts.size());
      for (size_t i = 0; i < parts.size(); i++)
      {
        if (c.name == "position_x")
          buf[i] = parts[i].x;
        else if (c.name == "position_y")
          buf[i] = parts[i].y;
        else if (c.name == "position_z")
          buf[i] = parts[i].z;
        else if (c.name == "velocity_x")
          buf[i] = parts[i].vx;
        else if (c.name == "velocity_y")
          buf[i] = parts[i].vy;
        else if (c.name == "velocity_z")
          buf[i] = parts[i].vz;
        else if (c.name == "mass")
          buf[i] = parts[i].mass;
        else
          buf[i] = parts[i].potential;
      }
      WriteRec(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(double)));
    }
    else if (c.name == "identity")
    {
      std::vector<int64_t> buf(parts.size());
      for (size_t i = 0; i < parts.size(); i++)
        buf[i] = parts[i].id;
      WriteRec(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int64_t)));
    }
    else if (c.name == "levelp")
    {
      std::vector<int32_t> buf(parts.size());
      for (size_t i = 0; i < parts.size(); i++)
        buf[i] = parts[i].levelp;
      WriteRec(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int32_t)));
    }
    else if (c.name == "family" || c.name == "tag")
    {
      std::vector<int8_t> buf(parts.size());
      for (size_t i = 0; i < parts.size(); i++)
        buf[i] = (c.name == "family") ? parts[i].family : parts[i].tag;
      WriteRec(fp, buf.data(), static_cast<int32_t>(buf.size() * sizeof(int8_t)));
    }
    else
    {
      verify(false);
    }
  }
  std::fclose(fp);
}

void WriteFof(const std::string &path, const std::vector<std::pair<int64_t, int64_t>> &rows, bool with_attr,
              int64_t null_val)
{
  std::vector<int64_t> pids(rows.size()), gids(rows.size());
  for (size_t i = 0; i < rows.size(); i++)
  {
    pids[i] = rows[i].first;
    gids[i] = rows[i].second;
  }

  hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  verify(file >= 0);

  hsize_t dims[1] = {static_cast<hsize_t>(rows.size())};
  hid_t space = H5Screate_simple(1, dims, nullptr);

  hid_t dp = H5Dcreate2(file, "ParticleIDs", H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (!pids.empty())
    verify(H5Dwrite(dp, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, pids.data()) >= 0);
  H5Dclose(dp);

  hid_t dg = H5Dcreate2(file, "GroupIDs", H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (!gids.empty())
    verify(H5Dwrite(dg, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, gids.data()) >= 0);
  H5Dclose(dg);
  H5Sclose(space);

  if (with_attr)
  {
    hid_t aspace = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(file, "NullGroupID", H5T_STD_I64LE, aspace, H5P_DEFAULT, H5P_DEFAULT);
    verify(H5Awrite(attr, H5T_NATIVE_INT64, &null_val) >= 0);
    H5Aclose(attr);
    H5Sclose(aspace);
  }
  H5Fclose(file);
}

/* Generate a cold, deeply self-bound spherical halo of N particles with deterministic
 * offsets and zero net momentum in the halo frame, converted into RAMSES code units. */
struct BoundClusterSpec
{
  int64_t id_start;
  int count;
  double radius_mpch;
  double base_mass_1e10; // in 10^10 Msun/h
  double vdisp_kms;
};

struct LocalTemplate
{
  std::vector<double> dx, dy, dz;
  std::vector<double> dvx, dvy, dvz;
  std::vector<double> mass_1e10;
};

LocalTemplate MakeClusterTemplate(const BoundClusterSpec &spec, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.05, 1.0);
  std::uniform_real_distribution<double> ucos(-1.0, 1.0);
  std::uniform_real_distribution<double> uphi(0.0, 2.0 * 3.14159265358979323846);
  std::normal_distribution<double> vnorm(0.0, spec.vdisp_kms);

  LocalTemplate t;
  t.dx.resize(spec.count);
  t.dy.resize(spec.count);
  t.dz.resize(spec.count);
  t.dvx.resize(spec.count);
  t.dvy.resize(spec.count);
  t.dvz.resize(spec.count);
  t.mass_1e10.resize(spec.count);

  double msum = 0.0, px = 0.0, py = 0.0, pz = 0.0;
  double mx = 0.0, my = 0.0, mz = 0.0;

  for (int i = 0; i < spec.count; i++)
  {
    /* Deterministic radial shells inside spec.radius_mpch so particle #0 sits near centre */
    double r = spec.radius_mpch * std::pow((i + 0.5) / spec.count, 0.6) * (0.85 + 0.15 * u01(rng));
    if (i == 0)
      r = 0.0;
    double costh = ucos(rng);
    double sinth = std::sqrt(std::max(0.0, 1.0 - costh * costh));
    double phi = uphi(rng);

    t.dx[i] = r * sinth * std::cos(phi);
    t.dy[i] = r * sinth * std::sin(phi);
    t.dz[i] = r * costh;

    /* Mixed particle masses (1.0x and 1.4x) */
    double m = spec.base_mass_1e10 * ((i % 3 == 0) ? 1.4 : 1.0);
    t.mass_1e10[i] = m;

    t.dvx[i] = (i == 0) ? 0.0 : vnorm(rng);
    t.dvy[i] = (i == 0) ? 0.0 : vnorm(rng);
    t.dvz[i] = (i == 0) ? 0.0 : vnorm(rng);

    msum += m;
    mx += m * t.dx[i];
    my += m * t.dy[i];
    mz += m * t.dz[i];
    px += m * t.dvx[i];
    py += m * t.dvy[i];
    pz += m * t.dvz[i];
  }

  for (int i = 0; i < spec.count; i++)
  {
    t.dx[i] -= mx / msum;
    t.dy[i] -= my / msum;
    t.dz[i] -= mz / msum;
    t.dvx[i] -= px / msum;
    t.dvy[i] -= py / msum;
    t.dvz[i] -= pz / msum;
  }
  return t;
}

void GenerateSyntheticSeries(const std::string &snap_root, const std::string &halo_root)
{
  MakeDir(snap_root);
  MakeDir(halo_root);

  const double box_mpch = 20.0;
  const double H0 = 70.0;
  const double h = H0 / 100.0;
  const double omega_m = 0.3;
  const double omega_l = 0.7;
  const double rhoc = 1.88e-29;

  /* 4 non-contiguous snapshot IDs: 2, 5, 9, 14 */
  const int snap_ids[4] = {2, 5, 9, 14};
  const double aexps[4] = {0.40, 0.50, 0.65, 0.80};
  const int ncpus[4] = {3, 5, 2, 6}; // <4, >4, <4, >4

  BoundClusterSpec specA{101, 45, 0.045, 1.1, 25.0}; // M ~ 56e10 Msun/h, |Phi| ~ 95,000 (km/s)^2
  BoundClusterSpec specB{201, 32, 0.040, 0.9, 22.0}; // M ~ 33e10 Msun/h, |Phi| ~ 65,000 (km/s)^2
  BoundClusterSpec specC{301, 26, 0.018, 0.6, 18.0}; // M ~ 18e10 Msun/h, compact satellite!

  LocalTemplate tplA = MakeClusterTemplate(specA, 111);
  LocalTemplate tplB = MakeClusterTemplate(specB, 222);
  LocalTemplate tplC = MakeClusterTemplate(specC, 333);

  std::vector<ColDef> cols_std = {
    {"position_x", 'd'}, {"position_y", 'd'}, {"position_z", 'd'}, {"velocity_x", 'd'},
    {"velocity_y", 'd'}, {"velocity_z", 'd'}, {"mass", 'd'},       {"identity", 'q'},
    {"levelp", 'i'},     {"family", 'b'},     {"tag", 'b'},        {"potential", 'd'},
  };
  std::vector<ColDef> cols_reordered = {
    {"family", 'b'},     {"identity", 'q'},   {"potential", 'd'},  {"mass", 'd'},
    {"velocity_z", 'd'}, {"velocity_y", 'd'}, {"velocity_x", 'd'}, {"levelp", 'i'},
    {"position_z", 'd'}, {"position_y", 'd'}, {"position_x", 'd'}, {"tag", 'b'},
  };

  for (int s = 0; s < 4; s++)
  {
    const int sid = snap_ids[s];
    const double a = aexps[s];
    const int ncpu = ncpus[s];

    const double unit_l = a * box_mpch * E2E_MPC_CM / h;
    const double unit_d = omega_m * rhoc * h * h / (a * a * a);
    const double unit_t = a * a / (H0 * 1.0e5 / E2E_MPC_CM);

    const double len_to_code = 1.0 / box_mpch;
    const double vel_to_code = 1.0e5 * unit_t / unit_l;
    const double mass1e10_to_code = (1.0e10 * E2E_MSUN_G / h) / (unit_d * unit_l * unit_l * unit_l);

    /* Cosmological H(a) in (km/s) / (Mpc/h comoving * a) so we cancel internal Hubble expansion
     * inside virialised haloes (physical dr = const => dx_comov = dr_phys / a, v_pec = -H(a)*a*dx + dv) */
    const double Hz_hbt = 100.0 * std::sqrt(omega_m / (a * a * a) + omega_l);

    auto append_halo = [&](const BoundClusterSpec &sp, const LocalTemplate &tpl, double cx, double cy, double cz,
                           double bvx, double bvy, double bvz, std::vector<RawPart> &out) {
      /* Keep physical size ~ constant by scaling comoving offset gently or fixed comoving with -Hz*a*dx */
      for (int i = 0; i < sp.count; i++)
      {
        RawPart p{};
        double px = cx + tpl.dx[i];
        double py = cy + tpl.dy[i];
        double pz = cz + tpl.dz[i];
        px = px - std::floor(px / box_mpch) * box_mpch;
        py = py - std::floor(py / box_mpch) * box_mpch;
        pz = pz - std::floor(pz / box_mpch) * box_mpch;

        double vx = bvx + tpl.dvx[i] - Hz_hbt * a * tpl.dx[i];
        double vy = bvy + tpl.dvy[i] - Hz_hbt * a * tpl.dy[i];
        double vz = bvz + tpl.dvz[i] - Hz_hbt * a * tpl.dz[i];

        p.x = px * len_to_code;
        p.y = py * len_to_code;
        p.z = pz * len_to_code;
        p.vx = vx * vel_to_code;
        p.vy = vy * vel_to_code;
        p.vz = vz * vel_to_code;
        p.mass = tpl.mass_1e10[i] * mass1e10_to_code;
        p.id = sp.id_start + i;
        p.levelp = 11;
        p.family = 1; // FAM_DM
        p.tag = 0;
        p.potential = -10.0;
        out.push_back(p);
      }
    };

    std::vector<RawPart> all_parts;

    /* Halo A: central moving slowly near (5.0, 5.0, 5.0) */
    append_halo(specA, tplA, 5.0 + 0.05 * s, 5.0 - 0.02 * s, 5.0 + 0.03 * s, 60.0, -25.0, 35.0, all_parts);

    /* Halo B: isolated central near (14.5, 13.5, 12.5) */
    append_halo(specB, tplB, 14.5 - 0.04 * s, 13.5 + 0.03 * s, 12.5 - 0.02 * s, -45.0, 35.0, -20.0, all_parts);

    /* Halo C: isolated FoF (GroupID 77) in outputs 0 & 1, then infalls into Halo A's FoF (GroupID 10)
     * as a satellite in outputs 2 & 3 at 0.25 Mpc/h separation with tangential orbital velocity! */
    const double c_offsets[4] = {0.75, 0.55, 0.26, 0.22};
    append_halo(specC, tplC, (5.0 + 0.05 * s) + c_offsets[s], 5.0 - 0.02 * s, 5.0 + 0.03 * s, -40.0, 155.0, 35.0,
                all_parts);

    /* 40 ungrouped background DM particles (IDs 1..40) */
    for (int i = 0; i < 40; i++)
    {
      RawPart bg{};
      bg.x = std::fmod(0.11 + 0.021 * i + 0.01 * s, 1.0);
      bg.y = std::fmod(0.73 + 0.017 * i, 1.0);
      bg.z = std::fmod(0.37 + 0.013 * i, 1.0);
      bg.vx = 10.0 * vel_to_code;
      bg.vy = -15.0 * vel_to_code;
      bg.vz = 5.0 * vel_to_code;
      bg.mass = 2.0 * mass1e10_to_code;
      bg.id = 1 + i;
      bg.levelp = 7;
      bg.family = 1;
      bg.tag = 0;
      bg.potential = -0.1;
      all_parts.push_back(bg);
    }

    /* 80 colliding star particles (family=2, IDs 1..40 and 101..140 colliding with DM!) + 30 tracers */
    for (int i = 0; i < 80; i++)
    {
      RawPart st{};
      st.x = 0.25;
      st.y = 0.25;
      st.z = 0.25;
      st.vx = 9999.0 * vel_to_code;
      st.vy = -9999.0 * vel_to_code;
      st.vz = 5555.0 * vel_to_code;
      st.mass = 50.0 * mass1e10_to_code;
      st.id = (i < 40) ? (1 + i) : (101 + (i - 40));
      st.levelp = 12;
      st.family = 2; // FAM_STAR
      st.tag = 0;
      st.potential = -50.0;
      all_parts.push_back(st);
    }
    for (int i = 0; i < 30; i++)
    {
      RawPart tr{};
      tr.x = 0.6;
      tr.y = 0.6;
      tr.z = 0.6;
      tr.vx = 0.0;
      tr.vy = 0.0;
      tr.vz = 0.0;
      tr.mass = 0.01 * mass1e10_to_code;
      tr.id = 1 + i;
      tr.levelp = 10;
      tr.family = static_cast<int8_t>(-(i % 3)); // 0, -1, -2 tracers
      tr.tag = 0;
      tr.potential = 0.0;
      all_parts.push_back(tr);
    }

    /* Deterministically shuffle all particles and distribute irregularly across ncpu files
     * (leaving file 1 empty when ncpu >= 5 to exercise empty files in end-to-end runs too!) */
    std::mt19937 rng(1000 + 97 * s);
    std::shuffle(all_parts.begin(), all_parts.end(), rng);

    std::vector<std::vector<RawPart>> per_cpu(ncpu);
    for (size_t idx = 0; idx < all_parts.size(); idx++)
    {
      int target = (ncpu >= 5) ? (1 + static_cast<int>(idx % (ncpu - 1))) : static_cast<int>(idx % ncpu);
      per_cpu[target].push_back(all_parts[idx]);
    }

    std::string out_dir = snap_root + "/output_" + Pad5(sid);
    MakeDir(out_dir);
    WriteInfo(out_dir + "/info_" + Pad5(sid) + ".txt", ncpu, a, H0, omega_m, omega_l, unit_l, unit_d, unit_t);
    const auto &cols = (s % 2 == 0) ? cols_std : cols_reordered;
    WriteDesc(out_dir + "/part_file_descriptor.txt", cols);
    for (int c = 0; c < ncpu; c++)
      WritePartOut(out_dir + "/part_" + Pad5(sid) + ".out" + Pad5(c + 1), ncpu, per_cpu[c], cols, (s % 2 == 0) ? 4 : 8);

    /* Build FoF catalogue rows and shuffle them thoroughly */
    bool use_attr = (s % 2 == 1);
    int64_t null_id = use_attr ? 888888888LL : -1LL;
    std::vector<std::pair<int64_t, int64_t>> fof_rows;
    for (int i = 0; i < specA.count; i++)
      fof_rows.emplace_back(specA.id_start + i, 10);
    for (int i = 0; i < specB.count; i++)
      fof_rows.emplace_back(specB.id_start + i, 250);
    for (int i = 0; i < specC.count; i++)
      fof_rows.emplace_back(specC.id_start + i, (s < 2) ? 77 : 10);
    /* Include half of the background DM particles with null_id, omit the other half */
    for (int i = 0; i < 20; i++)
      fof_rows.emplace_back(1 + i, null_id);

    std::shuffle(fof_rows.begin(), fof_rows.end(), rng);
    WriteFof(halo_root + "/fof_" + Pad5(sid) + ".hdf5", fof_rows, use_attr, null_id);
  }
}

void WriteHbtConfig(const std::string &cfg_path, const std::string &snap_root, const std::string &halo_root,
                    const std::string &sub_root)
{
  std::ofstream ofs(cfg_path, std::ios::out | std::ios::trunc);
  verify(ofs.is_open());
  ofs << "SnapshotPath " << snap_root << "\n";
  ofs << "HaloPath " << halo_root << "\n";
  ofs << "SubhaloPath " << sub_root << "\n";
  ofs << "SnapshotFormat ramses\n";
  ofs << "GroupFileFormat membership_hdf5\n";
  ofs << "GroupFileNamePattern fof_{snapshot:5}.hdf5\n";
  ofs << "MinSnapshotIndex 0\n";
  ofs << "MaxSnapshotIndex 3\n";
  ofs << "SnapshotIdList 2 5 9 14\n";
  ofs << "BoxSize 20.0\n";
  ofs << "SofteningHalo 0.002\n";
  ofs << "PeriodicBoundaryOn 1\n";
  ofs << "MaxConcurrentIO 2\n";
  ofs << "MinNumPartOfSub 20\n";
  ofs << "MinNumTracerPartOfSub 10\n";
  ofs << "SubCoreSizeMin 10\n";
  ofs << "MaxSampleSizeOfPotentialEstimate 0\n";
}

/* Independent HDF5 reader for HBT SubSnap outputs */
struct SubRecord
{
  int64_t TrackId;
  int64_t Nbound;
  float Mbound;
  int64_t HostHaloId;
  int64_t Rank;
  int Depth;
  int SnapshotOfBirth;
  int64_t MostBoundParticleId;
};

struct LoadedSubhalo
{
  SubRecord rec;
  std::vector<int64_t> bound_ids;
};

std::vector<LoadedSubhalo> ReadSubSnapCatalogue(const std::string &sub_root, int snapshot_id)
{
  std::string dir = sub_root + "/" + Pad3(snapshot_id);
  std::string f0_path = dir + "/SubSnap_" + Pad3(snapshot_id) + ".0.hdf5";

  hid_t f0 = H5Fopen(f0_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  verify(f0 >= 0);
  int nfiles = 0;
  {
    hid_t d = H5Dopen2(f0, "NumberOfFiles", H5P_DEFAULT);
    verify(d >= 0);
    verify(H5Dread(d, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &nfiles) >= 0);
    H5Dclose(d);
  }
  H5Fclose(f0);
  verify(nfiles >= 1);

  hid_t mem_sub = H5Tcreate(H5T_COMPOUND, sizeof(SubRecord));
  H5Tinsert(mem_sub, "TrackId", HOFFSET(SubRecord, TrackId), H5T_NATIVE_INT64);
  H5Tinsert(mem_sub, "Nbound", HOFFSET(SubRecord, Nbound), H5T_NATIVE_INT64);
  H5Tinsert(mem_sub, "Mbound", HOFFSET(SubRecord, Mbound), H5T_NATIVE_FLOAT);
  H5Tinsert(mem_sub, "HostHaloId", HOFFSET(SubRecord, HostHaloId), H5T_NATIVE_INT64);
  H5Tinsert(mem_sub, "Rank", HOFFSET(SubRecord, Rank), H5T_NATIVE_INT64);
  H5Tinsert(mem_sub, "Depth", HOFFSET(SubRecord, Depth), H5T_NATIVE_INT);
  H5Tinsert(mem_sub, "SnapshotOfBirth", HOFFSET(SubRecord, SnapshotOfBirth), H5T_NATIVE_INT);
  H5Tinsert(mem_sub, "MostBoundParticleId", HOFFSET(SubRecord, MostBoundParticleId), H5T_NATIVE_INT64);

  hid_t vlen_i64 = H5Tvlen_create(H5T_NATIVE_INT64);

  std::vector<LoadedSubhalo> out;
  for (int ifile = 0; ifile < nfiles; ifile++)
  {
    std::string fpath = dir + "/SubSnap_" + Pad3(snapshot_id) + "." + std::to_string(ifile) + ".hdf5";
    hid_t fp = H5Fopen(fpath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    verify(fp >= 0);

    hid_t ds = H5Dopen2(fp, "Subhalos", H5P_DEFAULT);
    verify(ds >= 0);
    hid_t sp = H5Dget_space(ds);
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    H5Sclose(sp);

    size_t nsub = static_cast<size_t>(dims[0]);
    if (nsub > 0)
    {
      std::vector<SubRecord> recs(nsub);
      verify(H5Dread(ds, mem_sub, H5S_ALL, H5S_ALL, H5P_DEFAULT, recs.data()) >= 0);

      hid_t dp = H5Dopen2(fp, "SubhaloParticles", H5P_DEFAULT);
      verify(dp >= 0);
      hid_t pspace = H5Dget_space(dp);
      std::vector<hvl_t> vl(nsub);
      verify(H5Dread(dp, vlen_i64, H5S_ALL, H5S_ALL, H5P_DEFAULT, vl.data()) >= 0);

      for (size_t i = 0; i < nsub; i++)
      {
        LoadedSubhalo ls{};
        ls.rec = recs[i];
        const int64_t *ptr = static_cast<const int64_t *>(vl[i].p);
        ls.bound_ids.assign(ptr, ptr + vl[i].len);
        std::sort(ls.bound_ids.begin(), ls.bound_ids.end());
        verify(static_cast<int64_t>(ls.bound_ids.size()) == ls.rec.Nbound);
        out.push_back(std::move(ls));
      }

      H5Dvlen_reclaim(vlen_i64, pspace, H5P_DEFAULT, vl.data());
      H5Sclose(pspace);
      H5Dclose(dp);
    }

    H5Dclose(ds);
    H5Fclose(fp);
  }

  H5Tclose(vlen_i64);
  H5Tclose(mem_sub);
  return out;
}

void RunHbtWithMpi(const std::string &mpiexec, const std::string &numproc_flag, const std::string &extra_mpi_flags,
                   int nprocs, const std::string &hbt_exe, const std::string &cfg_path)
{
  std::ostringstream cmd;
  cmd << "OMP_NUM_THREADS=2 \"" << mpiexec << "\" ";
  if (!extra_mpi_flags.empty())
    cmd << extra_mpi_flags << " ";
  cmd << numproc_flag << " " << nprocs << " \"" << hbt_exe << "\" \"" << cfg_path << "\"";

  std::cout << "Running end-to-end HBT (" << nprocs << " MPI ranks): " << cmd.str() << std::endl;
  int rc = std::system(cmd.str().c_str());
  verify(rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
}

int ClassifyCluster(const std::vector<int64_t> &ids)
{
  if (ids.empty())
    return -1;
  int64_t first = ids.front();
  int64_t last = ids.back();
  if (first >= 101 && last <= 145)
    return 0; // Halo A
  if (first >= 201 && last <= 232)
    return 1; // Halo B
  if (first >= 301 && last <= 326)
    return 2; // Halo C
  return -1;
}

} // namespace

int main(int argc, char *argv[])
{
  /* Expected args from CTest:
   * argv[1]: mpiexec executable
   * argv[2]: mpiexec numproc flag (e.g. -n or -np)
   * argv[3]: path to compiled HBT executable
   * argv[4]: working directory inside build tree
   * argv[5] (optional): HBT_MPI_TEST_FLAGS
   */
  verify(argc >= 5);
  std::string mpiexec = argv[1];
  std::string numproc_flag = argv[2];
  std::string hbt_exe = argv[3];
  std::string work_dir = argv[4];
  std::string extra_flags = (argc >= 6) ? std::string(argv[5]) : std::string("");

  MakeDir(work_dir);
  std::string snap_root = work_dir + "/snapshots";
  std::string halo_root = work_dir + "/halos";
  GenerateSyntheticSeries(snap_root, halo_root);

  const int rank_counts[3] = {1, 2, 4};
  const int snap_ids[4] = {2, 5, 9, 14};

  /* Run HBT on 1, 2, and 4 MPI ranks */
  std::string sub_roots[3];
  for (int r = 0; r < 3; r++)
  {
    int np = rank_counts[r];
    sub_roots[r] = work_dir + "/subcat_np" + std::to_string(np);
    MakeDir(sub_roots[r]);
    std::string cfg = work_dir + "/ramses_np" + std::to_string(np) + ".conf";
    WriteHbtConfig(cfg, snap_root, halo_root, sub_roots[r]);
    RunHbtWithMpi(mpiexec, numproc_flag, extra_flags, np, hbt_exe, cfg);
  }

  /* Verify persistence across snapshots and exact agreement across 1, 2, and 4 ranks */
  for (int r = 0; r < 3; r++)
  {
    int64_t track_for_cluster[3] = {-1, -1, -1};
    for (int s = 0; s < 4; s++)
    {
      auto subs = ReadSubSnapCatalogue(sub_roots[r], snap_ids[s]);
      verify(subs.size() == 3);

      bool seen[3] = {false, false, false};
      for (const auto &sub : subs)
      {
        verify(sub.rec.Nbound >= 20);
        verify(sub.rec.SnapshotOfBirth == 2);

        int cid = ClassifyCluster(sub.bound_ids);
        verify(cid >= 0 && cid < 3);
        verify(!seen[cid]);
        seen[cid] = true;

        /* Verify persistent TrackId across all 4 outputs */
        if (s == 0)
          track_for_cluster[cid] = sub.rec.TrackId;
        else
          verify(sub.rec.TrackId == track_for_cluster[cid]);

        /* Verify all DM particles of each synthetic halo stay bound and no star/bg leaked */
        if (cid == 0)
        {
          verify(sub.rec.Nbound == 45);
          verify(sub.rec.HostHaloId == 10);
          verify(sub.rec.Rank == 0);
          verify(sub.rec.Depth == 0);
        }
        else if (cid == 1)
        {
          verify(sub.rec.Nbound == 32);
          verify(sub.rec.HostHaloId == 250);
          verify(sub.rec.Rank == 0);
          verify(sub.rec.Depth == 0);
        }
        else if (cid == 2)
        {
          verify(sub.rec.Nbound == 26);
          if (s < 2)
          {
            verify(sub.rec.HostHaloId == 77);
            verify(sub.rec.Rank == 0);
            verify(sub.rec.Depth == 0);
          }
          else
          {
            /* Satellite subhalo inside Halo A's FoF group! */
            verify(sub.rec.HostHaloId == 10);
            verify(sub.rec.Rank == 1);
            verify(sub.rec.Depth == 1);
          }
        }
      }
      verify(seen[0] && seen[1] && seen[2]);
    }
  }

  /* Cross-rank comparison (np=1 vs np=2 vs np=4) at every output matched by particle content */
  for (int s = 0; s < 4; s++)
  {
    auto ref_subs = ReadSubSnapCatalogue(sub_roots[0], snap_ids[s]);
    std::map<std::vector<int64_t>, LoadedSubhalo> ref_by_particles;
    for (const auto &sub : ref_subs)
      ref_by_particles.emplace(sub.bound_ids, sub);
    verify(ref_by_particles.size() == 3);

    for (int r = 1; r < 3; r++)
    {
      auto cmp_subs = ReadSubSnapCatalogue(sub_roots[r], snap_ids[s]);
      verify(cmp_subs.size() == ref_subs.size());
      for (const auto &sub : cmp_subs)
      {
        auto it = ref_by_particles.find(sub.bound_ids);
        verify(it != ref_by_particles.end());
        const auto &ref = it->second;
        verify(sub.rec.Nbound == ref.rec.Nbound);
        verify(sub.rec.HostHaloId == ref.rec.HostHaloId);
        verify(sub.rec.Rank == ref.rec.Rank);
        verify(sub.rec.Depth == ref.rec.Depth);
        verify(sub.rec.SnapshotOfBirth == ref.rec.SnapshotOfBirth);
        verify(sub.rec.MostBoundParticleId == ref.rec.MostBoundParticleId);
        verify(std::abs(sub.rec.Mbound - ref.rec.Mbound) <= 1.0e-5f * ref.rec.Mbound);
      }
    }
  }

  std::cout << "End-to-end RAMSES test passed across 1, 2, and 4 MPI ranks." << std::endl;
  return 0;
}
