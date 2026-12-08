/* Tests for GroupFileFormat membership_hdf5 (src/io/membership_io).
 *
 * The particle snapshot is built in memory, distributed over ranks by the hash
 * of the particle ID as ParticleSnapshot_t::Load does, so these tests do not
 * depend on any snapshot reader. Covered:
 *   - file name patterns ({snapshot:N}, {file}, {name}) and attribute specs;
 *   - default names, shuffled rows, no-group value from an attribute or config;
 *   - custom nested dataset names and a no-group attribute stored as a length-1
 *     array in another group (the layout swiftfof writes);
 *   - several dataset pairs per file and catalogues split over several files;
 *   - independence from the number of MPI ranks;
 *   - empty catalogues;
 *   - errors: unequal lengths, unknown, duplicate or negative IDs, non-integer
 *     or missing datasets, missing files and a configured attribute that is
 *     absent;
 *   - parsing of the new configuration keys.
 */
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "config_parser.h"
#include "halo.h"
#include "hash_integers.h"
#include "hdf5.h"
#include "io/membership_io/membership_io.h"
#include "mpi_wrapper.h"
#include "snapshot.h"
#include "verify.h"

namespace
{
const int NUM_PARTICLES = 60;
const HBTInt FIRST_ID = 100;

void MakeDir(const std::string &path)
{
  mkdir(path.c_str(), 0755);
}

/* Expected group of particle i: 0, 42, 100007 (straddling the periodic
 * boundary) or none. */
HBTInt ExpectedGroup(int i)
{
  return (i < 12) ? 0 : (i < 30) ? 42 : (i < 45) ? 100007 : -1;
}

/* One dataset pair to write into a test file. */
struct PairSpec
{
  std::string pid_path, gid_path;
  std::vector<int64_t> pids, gids;
  hid_t gid_file_type;
  PairSpec() : gid_file_type(H5T_STD_I64LE)
  {
  }
};

struct AttrSpec
{
  std::string object; // "" or "/" for the file root
  std::string name;   // "" for no attribute
  int64_t value;
  bool as_array;   // write as a length-1 array instead of a scalar
  bool unsigned64; // write as unsigned 64-bit
  AttrSpec(const std::string &o = "", const std::string &n = "", int64_t v = 0, bool arr = false, bool u = false)
    : object(o), name(n), value(v), as_array(arr), unsigned64(u)
  {
  }
};

void WriteMembershipFile(const std::string &path, const std::vector<PairSpec> &pairs, const AttrSpec &attr = AttrSpec())
{
  hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  verify(file >= 0);
  hid_t lcpl = H5Pcreate(H5P_LINK_CREATE);
  H5Pset_create_intermediate_group(lcpl, 1);

  auto write = [&](const std::string &name, const std::vector<int64_t> &v, hid_t ftype) {
    hsize_t dims[1] = {static_cast<hsize_t>(v.size())};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dset = H5Dcreate2(file, name.c_str(), ftype, space, lcpl, H5P_DEFAULT, H5P_DEFAULT);
    verify(dset >= 0);
    if (!v.empty())
    {
      if (H5Tget_class(ftype) == H5T_FLOAT)
      {
        std::vector<double> d(v.begin(), v.end());
        verify(H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, d.data()) >= 0);
      }
      else
        verify(H5Dwrite(dset, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) >= 0);
    }
    H5Dclose(dset);
    H5Sclose(space);
  };
  for (const auto &p : pairs)
  {
    if (!p.pid_path.empty())
      write(p.pid_path, p.pids, H5T_STD_I64LE);
    if (!p.gid_path.empty())
      write(p.gid_path, p.gids, p.gid_file_type);
  }

  if (!attr.name.empty())
  {
    hid_t obj = file;
    if (!attr.object.empty() && attr.object != "/")
    {
      obj = H5Gcreate2(file, attr.object.c_str(), lcpl, H5P_DEFAULT, H5P_DEFAULT);
      verify(obj >= 0);
    }
    hsize_t one[1] = {1};
    hid_t aspace = attr.as_array ? H5Screate_simple(1, one, nullptr) : H5Screate(H5S_SCALAR);
    hid_t atype = attr.unsigned64 ? H5T_STD_U64LE : H5T_STD_I64LE;
    hid_t a = H5Acreate2(obj, attr.name.c_str(), atype, aspace, H5P_DEFAULT, H5P_DEFAULT);
    if (attr.unsigned64)
    {
      uint64_t u = static_cast<uint64_t>(attr.value);
      verify(H5Awrite(a, H5T_NATIVE_UINT64, &u) >= 0);
    }
    else
      verify(H5Awrite(a, H5T_NATIVE_INT64, &attr.value) >= 0);
    H5Aclose(a);
    H5Sclose(aspace);
    if (obj != file)
      H5Gclose(obj);
  }
  H5Pclose(lcpl);
  H5Fclose(file);
}

/* (particle ID, group ID) rows for the 60 test particles; particles 45..51 are
 * listed with the no-group value, 52..59 are left out. */
std::vector<std::pair<int64_t, int64_t>> BaseRows(int64_t null_id)
{
  std::vector<std::pair<int64_t, int64_t>> rows;
  for (int i = 0; i < 52; i++)
  {
    HBTInt g = ExpectedGroup(i);
    rows.emplace_back(FIRST_ID + i, g < 0 ? null_id : g);
  }
  return rows;
}

PairSpec PairFromRows(const std::string &pid_path, const std::string &gid_path,
                      const std::vector<std::pair<int64_t, int64_t>> &rows)
{
  PairSpec p;
  p.pid_path = pid_path;
  p.gid_path = gid_path;
  for (auto &r : rows)
  {
    p.pids.push_back(r.first);
    p.gids.push_back(r.second);
  }
  return p;
}

void ResetConfig(const std::string &dir, const std::string &pattern)
{
  HBTConfig = Parameter_t();
  HBTConfig.HaloPath = dir;
  HBTConfig.SnapshotPath = dir;
  HBTConfig.SubhaloPath = dir;
  HBTConfig.GroupFileFormat = "membership_hdf5";
  HBTConfig.GroupFileNamePattern = pattern;
  HBTConfig.GroupLoadedFullParticle = true;
  HBTConfig.MaxSnapshotIndex = 20;
  HBTConfig.BoxSize = 1.0;
  HBTConfig.BoxHalf = 0.5;
  HBTConfig.SofteningHalo = 0.001;
  HBTConfig.PeriodicBoundaryOn = true;
  HBTConfig.MaxConcurrentIO = 2;
}

/* Puts each test particle on the rank given by the hash of its ID, as
 * ParticleSnapshot_t::Load does, and builds the ID lookup table. */
void BuildSnapshot(MpiWorker_t &world, int snapshot_index, ParticleSnapshot_t &snap)
{
  snap.SetSnapshotIndex(snapshot_index);
  snap.Cosmology.Set(1.0, 0.3, 0.7);
  snap.Particles.clear();
  for (int i = 0; i < NUM_PARTICLES; i++)
  {
    HBTInt id = FIRST_ID + i;
    if (RankFromIdHash(id, world.size()) != world.rank())
      continue;
    Particle_t p(id);
    double x = (i < 12)   ? 0.15 + 0.001 * i
               : (i < 30) ? 0.55 + 0.001 * (i - 12)
               : (i < 45) ? ((i % 2 == 0) ? 0.995 + 0.0002 * (i - 30) : 0.005 - 0.0002 * (i - 30))
                          : 0.35 + 0.002 * (i - 45);
    p.ComovingPosition[0] = x;
    p.ComovingPosition[1] = 0.2 + 0.001 * i;
    p.ComovingPosition[2] = 0.3 + 0.001 * i;
    for (int d = 0; d < 3; d++)
      p.PhysicalVelocity[d] = 0.0;
    p.Mass = 1.0;
#ifndef DM_ONLY
    p.Type = TypeDM;
#ifdef HAS_THERMAL_ENERGY
    p.InternalEnergy = 0.0;
#endif
#endif
    p.HostId = -1;
    snap.Particles.push_back(p);
  }
  std::sort(snap.Particles.begin(), snap.Particles.end(),
            [](const Particle_t &a, const Particle_t &b) { return a.Id < b.Id; });
  HBTInt n = snap.Particles.size();
  MPI_Allreduce(&n, &snap.NumberOfParticlesOnAllNodes, 1, MPI_HBT_INT, MPI_SUM, world.Communicator);
  snap.FillParticleHash();
}

/* Gathers all groups to every rank, checking each group is whole on exactly
 * one rank and that its particles carry the right HostId. */
std::map<HBTInt, std::vector<HBTInt>> GatherGroups(MpiWorker_t &world, const HaloSnapshot_t &hs)
{
  std::vector<int64_t> local;
  local.push_back(static_cast<int64_t>(hs.Halos.size()));
  for (const auto &h : hs.Halos)
  {
    local.push_back(h.HaloId);
    local.push_back(static_cast<int64_t>(h.Particles.size()));
    for (const auto &p : h.Particles)
    {
      verify(p.HostId == h.HaloId);
      local.push_back(p.Id);
    }
  }
  int n = static_cast<int>(local.size());
  std::vector<int> counts(world.size()), displs(world.size(), 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world.Communicator);
  for (int r = 1; r < world.size(); r++)
    displs[r] = displs[r - 1] + counts[r - 1];
  std::vector<int64_t> all(displs.back() + counts.back());
  MPI_Allgatherv(local.data(), n, MPI_INT64_T, all.data(), counts.data(), displs.data(), MPI_INT64_T,
                 world.Communicator);

  std::map<HBTInt, std::vector<HBTInt>> groups;
  for (int r = 0; r < world.size(); r++)
  {
    size_t pos = displs[r];
    int64_t nh = all[pos++];
    for (int64_t i = 0; i < nh; i++)
    {
      HBTInt gid = all[pos++];
      int64_t np = all[pos++];
      std::vector<HBTInt> ids(all.begin() + pos, all.begin() + pos + np);
      pos += np;
      std::sort(ids.begin(), ids.end());
      verify(groups.emplace(gid, ids).second); // whole on exactly one rank
    }
  }
  return groups;
}

/* HostId of every test particle, gathered to all ranks. */
std::map<HBTInt, HBTInt> GatherHostIds(MpiWorker_t &world, const ParticleSnapshot_t &snap)
{
  std::vector<int64_t> local;
  for (const auto &p : snap.Particles)
  {
    local.push_back(p.Id);
    local.push_back(p.HostId);
  }
  int n = static_cast<int>(local.size());
  std::vector<int> counts(world.size()), displs(world.size(), 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world.Communicator);
  for (int r = 1; r < world.size(); r++)
    displs[r] = displs[r - 1] + counts[r - 1];
  std::vector<int64_t> all(displs.back() + counts.back());
  MPI_Allgatherv(local.data(), n, MPI_INT64_T, all.data(), counts.data(), displs.data(), MPI_INT64_T,
                 world.Communicator);
  std::map<HBTInt, HBTInt> host;
  for (size_t i = 0; i + 1 < all.size(); i += 2)
    host[all[i]] = all[i + 1];
  return host;
}

void CheckExpectedGroups(const std::map<HBTInt, std::vector<HBTInt>> &groups)
{
  verify(groups.size() == 3);
  for (HBTInt g : {0, 42, 100007})
  {
    std::vector<HBTInt> expected;
    for (int i = 0; i < NUM_PARTICLES; i++)
      if (ExpectedGroup(i) == g)
        expected.push_back(FIRST_ID + i);
    verify(groups.count(g) == 1);
    verify(groups.at(g) == expected);
  }
}

void CheckHostIds(const std::map<HBTInt, HBTInt> &host)
{
  verify(host.size() == NUM_PARTICLES);
  for (int i = 0; i < NUM_PARTICLES; i++)
    verify(host.at(FIRST_ID + i) == ExpectedGroup(i)); // ungrouped particles get ParticleNullGroupId (-1)
}

/* Loads the groups of one snapshot on the given communicator. */
std::map<HBTInt, std::vector<HBTInt>> LoadAndGather(MpiWorker_t &world, int snapshot_index,
                                                    std::map<HBTInt, HBTInt> *host = nullptr)
{
  ParticleSnapshot_t snap;
  BuildSnapshot(world, snapshot_index, snap);
  HaloSnapshot_t hs(world, snap);
  hs.UpdateParticles(world, snap);
  auto groups = GatherGroups(world, hs);
  if (host)
    *host = GatherHostIds(world, snap);
  return groups;
}

template <class Fn>
void VerifyThrowsContaining(Fn &&fn, const std::string &substr1, const std::string &substr2 = "")
{
  bool threw = false;
  std::string msg;
  try
  {
    fn();
  }
  catch (const std::exception &e)
  {
    threw = true;
    msg = e.what();
  }
  if (!threw || msg.find(substr1) == std::string::npos || (!substr2.empty() && msg.find(substr2) == std::string::npos))
  {
    std::cerr << "Expected an error containing '" << substr1 << "' and '" << substr2
              << "', got: " << (threw ? msg : std::string("no error")) << std::endl;
    verify(false);
  }
}

/* -------------------------------------------------------------------------- */
void TestPatternsAndAttributeSpecs()
{
  using MembershipIO::ExpandFileNamePattern;
  using MembershipIO::ParseAttributeSpec;
  bool uses_file = false;
  verify(ExpandFileNamePattern("fof_{snapshot:3}.hdf5", 7, "", -1, uses_file) == "fof_007.hdf5");
  verify(!uses_file);
  verify(ExpandFileNamePattern("fof_{snapshot:5}.hdf5", 127, "", -1, uses_file) == "fof_00127.hdf5");
  verify(ExpandFileNamePattern("fof_{snapshot}.hdf5", 1234, "", -1, uses_file) == "fof_1234.hdf5");
  verify(ExpandFileNamePattern("groups_{snapshot:3}/fof_{snapshot:3}.{file}.hdf5", 12, "", 4, uses_file) ==
         "groups_012/fof_012.4.hdf5");
  verify(uses_file);
  verify(ExpandFileNamePattern("{name}_fof.hdf5", 3, "snap_003_z2p0", -1, uses_file) == "snap_003_z2p0_fof.hdf5");

  VerifyThrowsContaining([&]() { ExpandFileNamePattern("fof_{snap}.hdf5", 1, "", -1, uses_file); },
                         "Unknown placeholder", "{snap}");
  VerifyThrowsContaining([&]() { ExpandFileNamePattern("fof_{snapshot.hdf5", 1, "", -1, uses_file); }, "Unmatched");
  VerifyThrowsContaining([&]() { ExpandFileNamePattern("fof_{snapshot:x}.hdf5", 1, "", -1, uses_file); }, "width");
  VerifyThrowsContaining([&]() { ExpandFileNamePattern("{name}.hdf5", 1, "", -1, uses_file); }, "snapshotlist.txt");
  VerifyThrowsContaining([&]() { ExpandFileNamePattern("fof.{file}.hdf5", 1, "", -1, uses_file); }, "{file}");

  std::string obj, name;
  ParseAttributeSpec("NullGroupID", obj, name);
  verify(obj == "/" && name == "NullGroupID");
  ParseAttributeSpec("/Header@GroupIDDefault", obj, name);
  verify(obj == "/Header" && name == "GroupIDDefault");
  ParseAttributeSpec("@Null", obj, name);
  verify(obj == "/" && name == "Null");
  VerifyThrowsContaining([&]() { ParseAttributeSpec("Header@", obj, name); }, "no attribute name");
}

/* -------------------------------------------------------------------------- */
void TestReading(MpiWorker_t &world, const std::string &base)
{
  const std::string dir = base + "/membership";
  if (world.rank() == 0)
  {
    MakeDir(dir);
    /* 1: default names, ordered rows, no-group value 999999999 from the root attribute */
    WriteMembershipFile(dir + "/fof_001.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", BaseRows(999999999))},
                        AttrSpec{"/", "NullGroupID", 999999999});

    /* 2: shuffled rows, no attribute: no-group value from GroupNullId (777777) */
    {
      auto rows = BaseRows(777777);
      std::mt19937 rng(20261208);
      std::shuffle(rows.begin(), rows.end(), rng);
      WriteMembershipFile(dir + "/fof_002.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", rows)});
    }

    /* 3: swiftfof layout: nested datasets, unsigned 64-bit length-1 array attribute in /Header */
    WriteMembershipFile(dir + "/fof_003.hdf5",
                        {PairFromRows("PartType1/ParticleIDs", "PartType1/FOFGroupIDs", BaseRows(2147483647))},
                        AttrSpec{"Header", "GroupIDDefault", 2147483647, true, true});

    /* 4: two dataset pairs in one file (DM, then "stars" holding the rest) */
    {
      auto rows = BaseRows(-1);
      std::vector<std::pair<int64_t, int64_t>> a(rows.begin(), rows.begin() + 20), b(rows.begin() + 20, rows.end());
      WriteMembershipFile(dir + "/fof_004.hdf5", {PairFromRows("PartType1/ParticleIDs", "PartType1/GroupIDs", a),
                                                  PairFromRows("PartType4/ParticleIDs", "PartType4/GroupIDs", b)});
    }

    /* 5: catalogue split over three files, the middle one empty; shuffled */
    {
      auto rows = BaseRows(-1);
      std::mt19937 rng(5);
      std::shuffle(rows.begin(), rows.end(), rng);
      std::vector<std::pair<int64_t, int64_t>> a(rows.begin(), rows.begin() + 30), b, c(rows.begin() + 30, rows.end());
      MakeDir(dir + "/groups_005");
      WriteMembershipFile(dir + "/groups_005/fof_005.0.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", a)});
      WriteMembershipFile(dir + "/groups_005/fof_005.1.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", b)});
      WriteMembershipFile(dir + "/groups_005/fof_005.2.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", c)});
    }

    /* 6: empty catalogue */
    WriteMembershipFile(dir + "/fof_006.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", {})});
  }
  MPI_Barrier(world.Communicator);

  std::map<HBTInt, HBTInt> host;

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  CheckExpectedGroups(LoadAndGather(world, 1, &host));
  CheckHostIds(host);

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  HBTConfig.GroupNullId = 777777;
  CheckExpectedGroups(LoadAndGather(world, 2, &host));
  CheckHostIds(host);

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  HBTConfig.GroupParticleIdDatasets = {"PartType1/ParticleIDs"};
  HBTConfig.GroupIdDatasets = {"PartType1/FOFGroupIDs"};
  HBTConfig.GroupNullIdAttribute = "/Header@GroupIDDefault";
  CheckExpectedGroups(LoadAndGather(world, 3, &host));
  CheckHostIds(host);

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  HBTConfig.GroupParticleIdDatasets = {"PartType1/ParticleIDs", "PartType4/ParticleIDs"};
  HBTConfig.GroupIdDatasets = {"PartType1/GroupIDs", "PartType4/GroupIDs"};
  CheckExpectedGroups(LoadAndGather(world, 4));

  ResetConfig(dir, "groups_{snapshot:3}/fof_{snapshot:3}.{file}.hdf5");
  CheckExpectedGroups(LoadAndGather(world, 5));

  /* Same groups on every number of ranks from 1 to world.size() */
  for (int np = 1; np <= world.size(); np++)
  {
    MPI_Comm sub;
    MPI_Comm_split(world.Communicator, world.rank() < np ? 1 : MPI_UNDEFINED, world.rank(), &sub);
    if (sub != MPI_COMM_NULL)
    {
      MpiWorker_t sub_world(sub);
      ResetConfig(dir, "fof_{snapshot:3}.hdf5");
      HBTConfig.GroupNullId = 777777;
      CheckExpectedGroups(LoadAndGather(sub_world, 2));
      ResetConfig(dir, "groups_{snapshot:3}/fof_{snapshot:3}.{file}.hdf5");
      CheckExpectedGroups(LoadAndGather(sub_world, 5));
      MPI_Comm_free(&sub);
    }
    MPI_Barrier(world.Communicator);
  }

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  verify(LoadAndGather(world, 6, &host).empty());
  for (auto &kv : host)
    verify(kv.second == -1);
}

/* -------------------------------------------------------------------------- */
void TestErrors(MpiWorker_t &world, const std::string &base)
{
  const std::string dir = base + "/membership_errors";
  if (world.rank() == 0)
  {
    MakeDir(dir);
    PairSpec unequal;
    unequal.pid_path = "ParticleIDs";
    unequal.gid_path = "GroupIDs";
    unequal.pids = {100, 101, 102, 103};
    unequal.gids = {0, 0, 0};
    WriteMembershipFile(dir + "/fof_001.hdf5", {unequal});

    WriteMembershipFile(dir + "/fof_002.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", {{100, 0}, {9999, 0}})});
    WriteMembershipFile(dir + "/fof_003.hdf5", {PairFromRows("ParticleIDs", "GroupIDs",
                                                             {{120, 42}, {100, 0}, {101, 0}, {102, 0}, {120, 42}})});
    WriteMembershipFile(dir + "/fof_004.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", {{100, 0}, {101, -5}})});

    PairSpec floats = PairFromRows("ParticleIDs", "GroupIDs", {{100, 0}, {101, 0}});
    floats.gid_file_type = H5T_IEEE_F64LE;
    WriteMembershipFile(dir + "/fof_005.hdf5", {floats});

    PairSpec missing = PairFromRows("ParticleIDs", "", {{100, 0}});
    WriteMembershipFile(dir + "/fof_006.hdf5", {missing});

    /* 7: no such file. 8: attribute configured explicitly but absent. */
    WriteMembershipFile(dir + "/fof_008.hdf5", {PairFromRows("ParticleIDs", "GroupIDs", {{100, 0}})});
  }
  MPI_Barrier(world.Communicator);

  auto load = [&](int index) {
    ParticleSnapshot_t snap;
    BuildSnapshot(world, index, snap);
    HaloSnapshot_t hs(world, snap);
  };

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  VerifyThrowsContaining([&]() { load(1); }, "length mismatch", "fof_001.hdf5");
  VerifyThrowsContaining([&]() { load(2); }, "9999", "not among the particles");
  VerifyThrowsContaining([&]() { load(3); }, "Duplicate particle ID 120");
  VerifyThrowsContaining([&]() { load(4); }, "Negative group ID -5");
  VerifyThrowsContaining([&]() { load(5); }, "integer datatype", "GroupIDs");
  VerifyThrowsContaining([&]() { load(6); }, "Missing required dataset 'GroupIDs'", "fof_006.hdf5");
  VerifyThrowsContaining([&]() { load(7); }, "fof_007.hdf5");

  HBTConfig.GroupNullIdAttribute = "/Header@GroupIDDefault";
  VerifyThrowsContaining([&]() { load(8); }, "/Header@GroupIDDefault", "not found");

  ResetConfig(dir, "fof_{snapshot:3}.hdf5");
  HBTConfig.GroupParticleIdDatasets = {"PartType9/ParticleIDs"};
  HBTConfig.GroupIdDatasets = {"PartType9/GroupIDs"};
  VerifyThrowsContaining([&]() { load(8); }, "Missing required dataset 'PartType9/ParticleIDs'");
}

/* -------------------------------------------------------------------------- */
void WriteConfig(const std::string &path, const std::string &dir, const std::string &extra)
{
  std::ofstream ofs(path, std::ios::trunc);
  verify(ofs.is_open());
  ofs << "SnapshotPath " << dir << "\nHaloPath " << dir << "\nSubhaloPath " << dir
      << "\nSnapshotFileBase snap\nMaxSnapshotIndex 2\n"
      << "BoxSize 1.0\nSofteningHalo 0.001\nGroupFileFormat membership_hdf5\n"
      << extra;
}

void TestConfig(MpiWorker_t &world, const std::string &base)
{
  if (world.rank() == 0)
  {
    const std::string cfg = base + "/membership_test.conf";
    WriteConfig(cfg, base,
                "GroupFileNamePattern fof_{snapshot:5}.hdf5\n"
                "GroupParticleIdDatasets PartType1/ParticleIDs PartType4/ParticleIDs\n"
                "GroupIdDatasets PartType1/FOFGroupIDs PartType4/FOFGroupIDs\n"
                "GroupNullIdAttribute /Header@GroupIDDefault\n"
                "GroupNullId 2147483647\n");
    Parameter_t parsed;
    parsed.ParseConfigFile(cfg.c_str());
    verify(parsed.GroupFileNamePattern == "fof_{snapshot:5}.hdf5");
    verify(parsed.GroupParticleIdDatasets.size() == 2 && parsed.GroupParticleIdDatasets[1] == "PartType4/ParticleIDs");
    verify(parsed.GroupIdDatasets.size() == 2 && parsed.GroupIdDatasets[0] == "PartType1/FOFGroupIDs");
    verify(parsed.GroupNullIdAttribute == "/Header@GroupIDDefault");
    verify(parsed.GroupNullId == 2147483647);
    verify(parsed.GroupLoadedFullParticle);
    verify(parsed.ParticleNullGroupId == -1); // internal no-host value is not changed

    WriteConfig(cfg, base, "GroupParticleIdDatasets ParticleIDs\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t p;
        p.ParseConfigFile(cfg.c_str());
      },
      "GroupFileNamePattern");

    WriteConfig(cfg, base, "GroupFileNamePattern fof.hdf5\nGroupParticleIdDatasets A B\nGroupIdDatasets C\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t p;
        p.ParseConfigFile(cfg.c_str());
      },
      "same, non-zero number");
  }
  MPI_Barrier(world.Communicator);

  /* The new keys reach every rank */
  if (world.rank() == 0)
  {
    HBTConfig = Parameter_t();
    HBTConfig.GroupFileNamePattern = "x_{snapshot:4}.h5";
    HBTConfig.GroupParticleIdDatasets = {"A/ids", "B/ids"};
    HBTConfig.GroupIdDatasets = {"A/gids", "B/gids"};
    HBTConfig.GroupNullIdAttribute = "Hdr@Null";
    HBTConfig.GroupNullId = 31337;
  }
  HBTConfig.BroadCast(world, 0);
  verify(HBTConfig.GroupFileNamePattern == "x_{snapshot:4}.h5");
  verify(HBTConfig.GroupParticleIdDatasets.size() == 2 && HBTConfig.GroupParticleIdDatasets[1] == "B/ids");
  verify(HBTConfig.GroupIdDatasets.size() == 2 && HBTConfig.GroupIdDatasets[0] == "A/gids");
  verify(HBTConfig.GroupNullIdAttribute == "Hdr@Null");
  verify(HBTConfig.GroupNullId == 31337);
}

} // namespace

int main(int argc, char *argv[])
{
  MPI_Init(&argc, &argv);
  MpiWorker_t world(MPI_COMM_WORLD);

  std::string exe = (argc > 0 && argv[0]) ? argv[0] : "";
  size_t slash = exe.find_last_of('/');
  std::string base =
    (argc > 1) ? argv[1] : ((slash != std::string::npos ? exe.substr(0, slash) : ".") + "/membership_test_data");
  if (world.rank() == 0)
    MakeDir(base);
  MPI_Barrier(world.Communicator);

  if (world.rank() == 0)
    TestPatternsAndAttributeSpecs();
  TestReading(world, base);
  TestErrors(world, base);
  TestConfig(world, base);

  MPI_Finalize();
  return 0;
}
