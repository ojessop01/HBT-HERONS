/* End-to-end test of SnapshotFormat generic_hdf5 with GroupFileFormat
 * membership_hdf5: runs the HBT executable on three synthetic Gadget-like
 * snapshots (two files each, kpc/h comoving positions, velocities stored as
 * v/sqrt(a), a dark matter mass table) holding two cold, self-bound clusters
 * and a few unbound field particles, on 1 and 2 MPI ranks.
 *
 * Checks that each cluster is found as one subhalo in every snapshot, keeps its
 * TrackId, stays fully bound, and that the subhalo catalogue reports its
 * position (Mpc/h), physical velocity (km/s) and mass (1e10 Msun/h) correctly,
 * which only holds if the unit conversions are right. Results must be the same
 * on 1 and 2 ranks.
 *
 * Arguments: mpiexec, its process-count flag, HBT executable, work directory,
 * optional extra mpiexec flags.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <vector>

#include "hdf5.h"
#include "verify.h"

namespace
{
void MakeDir(const std::string &p)
{
  mkdir(p.c_str(), 0755);
}

std::string Pad3(int n)
{
  char buf[16];
  snprintf(buf, sizeof(buf), "%03d", n);
  return buf;
}

const double BOX_MPCH = 10.0;
const double DM_MASS = 0.001; // 1e10 Msun/h
const double A_OF_SNAP[3] = {0.5, 0.55, 0.6};

struct Cluster
{
  int64_t id_start;
  int count;
  double centre[3]; // Mpc/h comoving, snapshot 0
  double drift[3];  // Mpc/h comoving per snapshot
  double bulk_v[3]; // physical km/s
  int64_t group_id;
};

const Cluster CLUSTERS[2] = {
  {1001, 300, {2.0, 3.0, 4.0}, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0}, 5},
  {2001, 200, {9.95, 6.0, 1.0}, {0.02, 0.01, 0.0}, {30.0, -20.0, 10.0}, 9}, // straddles the x boundary
};
const int NUM_FIELD = 100;

struct Part
{
  int64_t id;
  double x[3], v[3]; // Mpc/h comoving, physical km/s
};

std::vector<Part> ClusterParticles(const Cluster &c, int snap)
{
  std::mt19937 rng(static_cast<uint32_t>(c.id_start));
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> g(0.0, 1.0);
  std::vector<Part> out(c.count);
  double sum[3] = {0, 0, 0}, vsum[3] = {0, 0, 0};
  for (int i = 0; i < c.count; i++)
  {
    double r = 0.015 * std::pow((i + 0.5) / c.count, 0.6), dir[3];
    double n2;
    do
    {
      for (int d = 0; d < 3; d++)
        dir[d] = u(rng);
      n2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    } while (n2 > 1 || n2 < 1e-6);
    for (int d = 0; d < 3; d++)
    {
      out[i].x[d] = r * dir[d] / std::sqrt(n2);
      out[i].v[d] = 2.0 * g(rng); // cold: 2 km/s dispersion
      sum[d] += out[i].x[d];
      vsum[d] += out[i].v[d];
    }
    out[i].id = c.id_start + i;
  }
  for (auto &p : out)
    for (int d = 0; d < 3; d++)
    {
      p.x[d] += c.centre[d] + snap * c.drift[d] - sum[d] / c.count;
      p.v[d] += c.bulk_v[d] - vsum[d] / c.count;
    }
  return out;
}

std::vector<Part> FieldParticles()
{
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, BOX_MPCH);
  std::normal_distribution<double> g(0.0, 200.0); // fast: never bound
  std::vector<Part> out(NUM_FIELD);
  for (int i = 0; i < NUM_FIELD; i++)
  {
    out[i].id = 1 + i;
    for (int d = 0; d < 3; d++)
    {
      out[i].x[d] = u(rng);
      out[i].v[d] = g(rng);
    }
  }
  return out;
}

void WriteAttr(hid_t loc, const char *name, const std::vector<double> &v)
{
  hsize_t n = v.size();
  hid_t space = (n == 1) ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &n, nullptr);
  hid_t a = H5Acreate2(loc, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT);
  verify(H5Awrite(a, H5T_NATIVE_DOUBLE, v.data()) >= 0);
  H5Aclose(a);
  H5Sclose(space);
}

void WriteData(hid_t loc, const char *name, hid_t ftype, hid_t mtype, const void *buf, hsize_t n, hsize_t ncols)
{
  hsize_t dims[2] = {n, ncols};
  hid_t space = H5Screate_simple(ncols ? 2 : 1, dims, nullptr);
  hid_t d = H5Dcreate2(loc, name, ftype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (n)
    verify(H5Dwrite(d, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
  H5Dclose(d);
  H5Sclose(space);
}

void GenerateSeries(const std::string &snap_root, const std::string &halo_root)
{
  MakeDir(snap_root);
  MakeDir(halo_root);
  for (int s = 0; s < 3; s++)
  {
    const double a = A_OF_SNAP[s];
    std::vector<Part> all = FieldParticles();
    std::vector<int64_t> member_ids, member_groups;
    for (const auto &c : CLUSTERS)
      for (const auto &p : ClusterParticles(c, s))
      {
        all.push_back(p);
        member_ids.push_back(p.id);
        member_groups.push_back(c.group_id);
      }
    std::shuffle(all.begin(), all.end(), std::mt19937(100 + s));

    /* Two files, written in Gadget conventions */
    std::string dir = snap_root + "/snapdir_" + Pad3(s);
    MakeDir(dir);
    size_t half = all.size() / 2;
    for (int f = 0; f < 2; f++)
    {
      size_t lo = f ? half : 0, hi = f ? all.size() : half;
      std::vector<double> pos, vel;
      std::vector<uint64_t> ids;
      for (size_t i = lo; i < hi; i++)
      {
        for (int d = 0; d < 3; d++)
        {
          double x = std::fmod(all[i].x[d] + BOX_MPCH, BOX_MPCH);
          pos.push_back(1000.0 * x);                 // kpc/h
          vel.push_back(all[i].v[d] / std::sqrt(a)); // Gadget u = v / sqrt(a)
        }
        ids.push_back(static_cast<uint64_t>(all[i].id));
      }
      std::string path = dir + "/snap_" + Pad3(s) + "." + std::to_string(f) + ".hdf5";
      hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
      verify(file >= 0);
      hid_t hdr = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      WriteAttr(hdr, "Time", {a});
      WriteAttr(hdr, "Omega0", {0.3});
      WriteAttr(hdr, "OmegaLambda", {0.7});
      WriteAttr(hdr, "HubbleParam", {0.7});
      WriteAttr(hdr, "BoxSize", {1000.0 * BOX_MPCH});
      WriteAttr(hdr, "MassTable", {0, DM_MASS, 0, 0, 0, 0});
      H5Gclose(hdr);
      hid_t grp = H5Gcreate2(file, "PartType1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      hsize_t n = hi - lo;
      WriteData(grp, "Coordinates", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, pos.data(), n, 3);
      WriteData(grp, "Velocities", H5T_IEEE_F32LE, H5T_NATIVE_DOUBLE, vel.data(), n, 3);
      WriteData(grp, "ParticleIDs", H5T_STD_U64LE, H5T_NATIVE_UINT64, ids.data(), n, 0);
      H5Gclose(grp);
      H5Fclose(file);
    }

    /* FoF memberships: cluster particles only, field particles omitted */
    std::string fof = halo_root + "/fof_" + Pad3(s) + ".hdf5";
    hid_t file = H5Fcreate(fof.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    WriteData(file, "ParticleIDs", H5T_STD_I64LE, H5T_NATIVE_INT64, member_ids.data(), member_ids.size(), 0);
    WriteData(file, "GroupIDs", H5T_STD_I64LE, H5T_NATIVE_INT64, member_groups.data(), member_groups.size(), 0);
    H5Fclose(file);
  }
}

void WriteHbtConfig(const std::string &path, const std::string &snap_root, const std::string &halo_root,
                    const std::string &sub_root)
{
  std::ofstream ofs(path, std::ios::trunc);
  verify(ofs.is_open());
  ofs << "SnapshotPath " << snap_root << "\nHaloPath " << halo_root << "\nSubhaloPath " << sub_root << "\n"
      << "SnapshotFormat generic_hdf5\n"
      << "SnapshotFileNamePattern snapdir_{snapshot:3}/snap_{snapshot:3}.{file}.hdf5\n"
      << "SnapshotParticleTypes 1\n"
      << "SnapshotMassTableAttribute /Header@MassTable\n"
      << "SnapshotBoxSize /Header@BoxSize\n"
      << "SnapshotLengthFactor 0.001\n"
      << "SnapshotVelocityAExponent 0.5\n"
      << "GroupFileFormat membership_hdf5\n"
      << "GroupFileNamePattern fof_{snapshot:3}.hdf5\n"
      << "MinSnapshotIndex 0\nMaxSnapshotIndex 2\n"
      << "BoxSize " << BOX_MPCH << "\nSofteningHalo 0.0005\nPeriodicBoundaryOn 1\n"
      << "MaxConcurrentIO 2\nMinNumPartOfSub 20\nMaxSampleSizeOfPotentialEstimate 0\n"
#ifndef DM_ONLY
      << "TracerParticleTypes 1\n"
#endif
    ;
}

struct SubRecord
{
  int64_t TrackId;
  int64_t Nbound;
  float Mbound;
  float Pos[3];
  float Vel[3];
};

std::vector<SubRecord> ReadSubhalos(const std::string &sub_root, int snap, std::vector<std::vector<int64_t>> &ids)
{
  std::string dir = sub_root + "/" + Pad3(snap);
  hsize_t three = 3;
  hid_t f3 = H5Tarray_create2(H5T_NATIVE_FLOAT, 1, &three);
  hid_t mem = H5Tcreate(H5T_COMPOUND, sizeof(SubRecord));
  H5Tinsert(mem, "TrackId", HOFFSET(SubRecord, TrackId), H5T_NATIVE_INT64);
  H5Tinsert(mem, "Nbound", HOFFSET(SubRecord, Nbound), H5T_NATIVE_INT64);
  H5Tinsert(mem, "Mbound", HOFFSET(SubRecord, Mbound), H5T_NATIVE_FLOAT);
  H5Tinsert(mem, "ComovingMostBoundPosition", HOFFSET(SubRecord, Pos), f3);
  H5Tinsert(mem, "PhysicalAverageVelocity", HOFFSET(SubRecord, Vel), f3);
  hid_t vlen = H5Tvlen_create(H5T_NATIVE_INT64);

  std::vector<SubRecord> out;
  ids.clear();
  for (int f = 0;; f++)
  {
    std::string path = dir + "/SubSnap_" + Pad3(snap) + "." + std::to_string(f) + ".hdf5";
    std::ifstream probe(path);
    if (!probe.good())
      break;
    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    verify(file >= 0);
    hid_t ds = H5Dopen2(file, "Subhalos", H5P_DEFAULT);
    hid_t sp = H5Dget_space(ds);
    hsize_t n = 0;
    H5Sget_simple_extent_dims(sp, &n, nullptr);
    H5Sclose(sp);
    if (n)
    {
      std::vector<SubRecord> recs(n);
      verify(H5Dread(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, recs.data()) >= 0);
      hid_t dp = H5Dopen2(file, "SubhaloParticles", H5P_DEFAULT);
      hid_t pspace = H5Dget_space(dp);
      std::vector<hvl_t> vl(n);
      verify(H5Dread(dp, vlen, H5S_ALL, H5S_ALL, H5P_DEFAULT, vl.data()) >= 0);
      for (hsize_t i = 0; i < n; i++)
      {
        const int64_t *p = static_cast<const int64_t *>(vl[i].p);
        std::vector<int64_t> v(p, p + vl[i].len);
        std::sort(v.begin(), v.end());
        ids.push_back(v);
        out.push_back(recs[i]);
      }
      H5Dvlen_reclaim(vlen, pspace, H5P_DEFAULT, vl.data());
      H5Sclose(pspace);
      H5Dclose(dp);
    }
    H5Dclose(ds);
    H5Fclose(file);
  }
  H5Tclose(vlen);
  H5Tclose(mem);
  H5Tclose(f3);
  return out;
}

void RunHbt(const std::string &mpiexec, const std::string &np_flag, const std::string &extra, int np,
            const std::string &hbt, const std::string &cfg)
{
  std::ostringstream cmd;
  cmd << "OMP_NUM_THREADS=2 \"" << mpiexec << "\" " << (extra.empty() ? "" : extra + " ") << np_flag << " " << np
      << " \"" << hbt << "\" \"" << cfg << "\"";
  std::cout << "Running: " << cmd.str() << std::endl;
  int rc = std::system(cmd.str().c_str());
  verify(rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
}

} // namespace

int main(int argc, char *argv[])
{
  verify(argc >= 5);
  const std::string mpiexec = argv[1], np_flag = argv[2], hbt = argv[3], work = argv[4];
  const std::string extra = (argc >= 6) ? argv[5] : "";
  MakeDir(work);
  const std::string snap_root = work + "/snapshots", halo_root = work + "/groups";
  GenerateSeries(snap_root, halo_root);

  std::map<int, std::vector<std::vector<int64_t>>> reference; // snapshot -> sorted bound IDs per subhalo
  for (int np : {1, 2})
  {
    const std::string sub_root = work + "/subcat_np" + std::to_string(np);
    MakeDir(sub_root);
    const std::string cfg = work + "/generic_np" + std::to_string(np) + ".conf";
    WriteHbtConfig(cfg, snap_root, halo_root, sub_root);
    RunHbt(mpiexec, np_flag, extra, np, hbt, cfg);

    int64_t track_of[2] = {-1, -1};
    for (int s = 0; s < 3; s++)
    {
      std::vector<std::vector<int64_t>> ids;
      auto subs = ReadSubhalos(sub_root, s, ids);
      int found = 0;
      for (size_t i = 0; i < subs.size(); i++)
      {
        if (subs[i].Nbound < 20)
          continue; // orphans or field
        int c = (ids[i].front() >= 2001) ? 1 : 0;
        const Cluster &cl = CLUSTERS[c];
        found++;
        /* fully bound, nothing from the other cluster or the field */
        verify(subs[i].Nbound == cl.count);
        verify(ids[i].front() == cl.id_start && ids[i].back() == cl.id_start + cl.count - 1);
        /* same track in every snapshot */
        if (track_of[c] < 0)
          track_of[c] = subs[i].TrackId;
        verify(subs[i].TrackId == track_of[c]);
        /* mass in 1e10 Msun/h, position in comoving Mpc/h, velocity in physical km/s */
        verify(std::abs(subs[i].Mbound - cl.count * DM_MASS) < 1e-4 * cl.count * DM_MASS);
        for (int d = 0; d < 3; d++)
        {
          double expect = std::fmod(cl.centre[d] + s * cl.drift[d] + BOX_MPCH, BOX_MPCH);
          double dx = std::abs(subs[i].Pos[d] - expect);
          dx = std::min(dx, BOX_MPCH - dx);
          verify(dx < 0.01);
          verify(std::abs(subs[i].Vel[d] - cl.bulk_v[d]) < 0.5);
        }
      }
      verify(found == 2);
      std::sort(ids.begin(), ids.end());
      if (np == 1)
        reference[s] = ids;
      else
        verify(ids == reference[s]); // same subhaloes on 1 and 2 ranks
    }
  }
  std::cout << "End-to-end generic_hdf5 test passed on 1 and 2 MPI ranks." << std::endl;
  return 0;
}
