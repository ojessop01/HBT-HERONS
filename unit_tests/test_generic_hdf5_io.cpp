/* Tests for SnapshotFormat generic_hdf5 (src/io/generic_hdf5_io).
 *
 * Writes small synthetic snapshots in two layouts and checks that every
 * particle is loaded once with the expected ID, type, comoving position,
 * physical velocity and mass:
 *   - Gadget-like: two files, kpc/h comoving positions, sqrt(a)-scaled
 *     velocities, a mass table for dark matter, a Masses dataset and an ID
 *     offset for stars (hydro builds), a missing group in the second file,
 *     unsigned 64-bit IDs and positions outside the box that must be wrapped;
 *   - SWIFT-like: one file, h-free Mpc and 1e10 Msun with header values in a
 *     differently named group and one given as a number in the config.
 * Also checks independence from the number of MPI ranks, the error messages
 * for broken files and settings, and parsing and broadcasting of the keys.
 */
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "config_parser.h"
#include "hdf5.h"
#include "io/generic_hdf5_io/generic_hdf5_io.h"
#include "mpi_wrapper.h"
#include "snapshot.h"
#include "verify.h"

namespace
{
void MakeDir(const std::string &path)
{
  mkdir(path.c_str(), 0755);
}

/* Minimal HDF5 writing helpers ---------------------------------------------- */
hid_t Lcpl()
{
  hid_t lcpl = H5Pcreate(H5P_LINK_CREATE);
  H5Pset_create_intermediate_group(lcpl, 1);
  return lcpl;
}

void WriteDataset(hid_t file, const std::string &name, hid_t ftype, hid_t mtype, const void *data, hsize_t n,
                  hsize_t ncols)
{
  hsize_t dims[2] = {n, ncols};
  hid_t space = H5Screate_simple(ncols > 0 ? 2 : 1, dims, nullptr);
  hid_t lcpl = Lcpl();
  hid_t dset = H5Dcreate2(file, name.c_str(), ftype, space, lcpl, H5P_DEFAULT, H5P_DEFAULT);
  verify(dset >= 0);
  if (n > 0)
    verify(H5Dwrite(dset, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0);
  H5Dclose(dset);
  H5Pclose(lcpl);
  H5Sclose(space);
}

void WriteAttr(hid_t file, const std::string &group, const std::string &name, const std::vector<double> &v)
{
  hid_t obj = file;
  if (!group.empty())
  {
    if (H5Lexists(file, group.c_str(), H5P_DEFAULT) > 0)
      obj = H5Gopen2(file, group.c_str(), H5P_DEFAULT);
    else
    {
      hid_t lcpl = Lcpl();
      obj = H5Gcreate2(file, group.c_str(), lcpl, H5P_DEFAULT, H5P_DEFAULT);
      H5Pclose(lcpl);
    }
  }
  hsize_t n = v.size();
  hid_t space = (n == 1) ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &n, nullptr);
  hid_t a = H5Acreate2(obj, name.c_str(), H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT);
  verify(H5Awrite(a, H5T_NATIVE_DOUBLE, v.data()) >= 0);
  H5Aclose(a);
  H5Sclose(space);
  if (obj != file)
    H5Gclose(obj);
}

/* A particle as written to the file (raw units) and as expected in HBT units. */
struct TestParticle
{
  int type;
  int64_t raw_id;
  double pos[3], vel[3], mass; // raw file values
  int64_t id;                  // expected HBT ID
  double x[3], v[3], m;        // expected HBT values
};

/* Particles of one type in one file. */
void WriteType(hid_t file, const std::string &group, const std::vector<TestParticle> &parts, bool write_mass,
               bool unsigned_ids, int pos_cols = 3)
{
  std::vector<double> pos, vel, mass;
  std::vector<int64_t> ids;
  for (const auto &p : parts)
  {
    for (int d = 0; d < pos_cols; d++)
      pos.push_back(p.pos[d]);
    for (int d = 0; d < 3; d++)
      vel.push_back(p.vel[d]);
    mass.push_back(p.mass);
    ids.push_back(p.raw_id);
  }
  hsize_t n = parts.size();
  WriteDataset(file, group + "/Coordinates", H5T_IEEE_F32LE, H5T_NATIVE_DOUBLE, pos.data(), n, pos_cols);
  WriteDataset(file, group + "/Velocities", H5T_IEEE_F32LE, H5T_NATIVE_DOUBLE, vel.data(), n, 3);
  WriteDataset(file, group + "/ParticleIDs", unsigned_ids ? H5T_STD_U64LE : H5T_STD_I32LE, H5T_NATIVE_INT64, ids.data(),
               n, 0);
  if (write_mass)
    WriteDataset(file, group + "/Masses", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, mass.data(), n, 0);
}

/* Gadget-like snapshot ------------------------------------------------------- */
const double G_A = 0.5, G_H = 0.7, G_BOX_KPCH = 20000.0, G_DM_MASS = 0.01;
const int64_t STAR_ID_OFFSET = 1000000;

double Wrap(double x, double box)
{
  x = std::fmod(x, box);
  return x < 0 ? x + box : x;
}

std::vector<TestParticle> GadgetParticles(bool with_stars)
{
  std::vector<TestParticle> parts;
  for (int i = 0; i < 50; i++)
  {
    TestParticle p{};
    p.type = 1;
    p.raw_id = 1 + i;
    double raw[3] = {1000.0 + 300.0 * i, 5000.0 + 10.0 * i, 7000.0};
    if (i == 7)
      raw[0] = G_BOX_KPCH + 500.0; // outside the box: wraps to 0.5 Mpc/h
    if (i == 8)
      raw[1] = -250.0; // negative: wraps to 19.75 Mpc/h
    for (int d = 0; d < 3; d++)
    {
      p.pos[d] = raw[d];
      p.vel[d] = 10.0 * (d + 1) + i; // Gadget u = v / sqrt(a)
      p.x[d] = Wrap(raw[d], G_BOX_KPCH) / 1000.0;
      p.v[d] = p.vel[d] * std::sqrt(G_A);
    }
    p.mass = G_DM_MASS;
    p.m = G_DM_MASS;
    p.id = p.raw_id;
    parts.push_back(p);
  }
  if (with_stars)
    for (int i = 0; i < 10; i++)
    {
      TestParticle p{};
      p.type = 4;
      p.raw_id = 1 + i; // collides with dark matter IDs without the offset
      for (int d = 0; d < 3; d++)
      {
        p.pos[d] = 2000.0 + 100.0 * i + d;
        p.vel[d] = -5.0 * (d + 1);
        p.x[d] = p.pos[d] / 1000.0;
        p.v[d] = p.vel[d] * std::sqrt(G_A);
      }
      p.mass = 0.002 + 0.0001 * i;
      p.m = p.mass;
      p.id = p.raw_id + STAR_ID_OFFSET;
      parts.push_back(p);
    }
  return parts;
}

void WriteGadgetSnapshot(const std::string &dir, int snap, const std::vector<TestParticle> &parts)
{
  std::vector<TestParticle> dm0, dm1, stars;
  for (const auto &p : parts)
  {
    if (p.type == 4)
      stars.push_back(p);
    else if (p.raw_id <= 30)
      dm0.push_back(p);
    else
      dm1.push_back(p);
  }
  char name[256];
  for (int f = 0; f < 2; f++)
  {
    snprintf(name, sizeof(name), "%s/snapdir_%03d/snap_%03d.%d.hdf5", dir.c_str(), snap, snap, f);
    hid_t file = H5Fcreate(name, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    verify(file >= 0);
    WriteAttr(file, "Header", "Time", {G_A});
    WriteAttr(file, "Header", "Omega0", {0.3});
    WriteAttr(file, "Header", "OmegaLambda", {0.7});
    WriteAttr(file, "Header", "HubbleParam", {G_H});
    WriteAttr(file, "Header", "BoxSize", {G_BOX_KPCH});
    WriteAttr(file, "Header", "MassTable", {0, G_DM_MASS, 0, 0, 0, 0});
    WriteType(file, "PartType1", f == 0 ? dm0 : dm1, false, true);
    if (f == 0 && !stars.empty())
      WriteType(file, "PartType4", stars, true, false); // file 1 has no PartType4 group
    H5Fclose(file);
  }
}

void GadgetConfig(const std::string &dir, bool with_stars)
{
  HBTConfig = Parameter_t();
  HBTConfig.SnapshotPath = dir;
  HBTConfig.SnapshotFormat = "generic_hdf5";
  HBTConfig.SnapshotFileNamePattern = "snapdir_{snapshot:3}/snap_{snapshot:3}.{file}.hdf5";
  HBTConfig.SnapshotParticleTypes = with_stars ? std::vector<int>{1, 4} : std::vector<int>{1};
  if (with_stars)
    HBTConfig.SnapshotTypeIdOffsets = {0, STAR_ID_OFFSET};
  HBTConfig.SnapshotMassTableAttribute = "/Header@MassTable";
  HBTConfig.SnapshotBoxSize = "/Header@BoxSize";
  HBTConfig.SnapshotLengthFactor = 1e-3; // kpc/h -> Mpc/h
  HBTConfig.SnapshotVelocityAExponent = 0.5;
  HBTConfig.BoxSize = 20.0;
  HBTConfig.BoxHalf = 10.0;
  HBTConfig.SofteningHalo = 0.001;
  HBTConfig.PeriodicBoundaryOn = true;
  HBTConfig.MaxConcurrentIO = 2;
  PhysicalConst::H0 = 100.0;
}

/* SWIFT-like snapshot -------------------------------------------------------- */
const double S_A = 0.25, S_H = 0.6777, S_BOX_MPC = 10.0;

std::vector<TestParticle> SwiftParticles()
{
  std::vector<TestParticle> parts;
  for (int i = 0; i < 40; i++)
  {
    TestParticle p{};
    p.type = 1;
    p.raw_id = 5000 + 3 * i;
    for (int d = 0; d < 3; d++)
    {
      p.pos[d] = 0.2 * i + 0.01 * d;  // comoving Mpc (no h)
      p.vel[d] = 100.0 - 2.0 * i - d; // peculiar km/s
      p.x[d] = p.pos[d] * S_H;
      p.v[d] = p.vel[d];
    }
    p.mass = 0.05 + 0.001 * i; // 1e10 Msun
    p.m = p.mass * S_H;
    p.id = p.raw_id;
    parts.push_back(p);
  }
  return parts;
}

void WriteSwiftSnapshot(const std::string &path, const std::vector<TestParticle> &parts)
{
  hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  verify(file >= 0);
  WriteAttr(file, "Cosmology", "Scale-factor", {S_A});
  WriteAttr(file, "Cosmology", "Omega_m", {0.307});
  WriteAttr(file, "Cosmology", "h", {S_H});
  WriteAttr(file, "Header", "BoxSize", {S_BOX_MPC, S_BOX_MPC, S_BOX_MPC});
  WriteType(file, "DMParticles", parts, true, false);
  H5Fclose(file);
}

void SwiftConfig(const std::string &dir)
{
  HBTConfig = Parameter_t();
  HBTConfig.SnapshotPath = dir;
  HBTConfig.SnapshotFormat = "generic_hdf5";
  HBTConfig.SnapshotFileNamePattern = "swift_{snapshot:4}.hdf5";
  HBTConfig.SnapshotParticleGroups = {"DMParticles"};
  HBTConfig.SnapshotScaleFactor = "Cosmology@Scale-factor";
  HBTConfig.SnapshotOmegaM0 = "Cosmology@Omega_m";
  HBTConfig.SnapshotOmegaLambda0 = "0.693";
  HBTConfig.SnapshotHubbleParam = "Cosmology@h";
  HBTConfig.SnapshotLengthHExponent = 1.0; // Mpc -> Mpc/h
  HBTConfig.SnapshotMassHExponent = 1.0;   // 1e10 Msun -> 1e10 Msun/h
  HBTConfig.BoxSize = static_cast<HBTReal>(S_BOX_MPC * S_H);
  HBTConfig.BoxHalf = HBTConfig.BoxSize / 2;
  HBTConfig.SofteningHalo = 0.001;
  HBTConfig.PeriodicBoundaryOn = true;
  HBTConfig.MaxConcurrentIO = 3;
  PhysicalConst::H0 = 100.0;
}

/* Checking ------------------------------------------------------------------- */
std::map<HBTInt, Particle_t> GatherParticles(MpiWorker_t &world, const ParticleSnapshot_t &snap)
{
  int n = static_cast<int>(snap.Particles.size());
  std::vector<int> counts(world.size()), displs(world.size(), 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world.Communicator);
  for (int r = 1; r < world.size(); r++)
    displs[r] = displs[r - 1] + counts[r - 1];
  MPI_Datatype ptype;
  Particle_t().create_MPI_type(ptype);
  std::vector<Particle_t> all(displs.back() + counts.back());
  Particle_t dummy{};
  MPI_Allgatherv(n ? snap.Particles.data() : &dummy, n, ptype, all.empty() ? &dummy : all.data(), counts.data(),
                 displs.data(), ptype, world.Communicator);
  MPI_Type_free(&ptype);
  std::map<HBTInt, Particle_t> by_id;
  for (const auto &p : all)
    verify(by_id.emplace(p.Id, p).second); // every particle loaded exactly once
  return by_id;
}

void CheckParticles(const std::map<HBTInt, Particle_t> &loaded, const std::vector<TestParticle> &expected, double box)
{
  verify(loaded.size() == expected.size());
  for (const auto &e : expected)
  {
    auto it = loaded.find(e.id);
    verify(it != loaded.end());
    const Particle_t &p = it->second;
    for (int d = 0; d < 3; d++)
    {
      double dx = std::abs(p.ComovingPosition[d] - e.x[d]);
      dx = std::min(dx, box - dx);
      verify(dx <= 1e-5 * box);
      verify(p.ComovingPosition[d] >= 0 && p.ComovingPosition[d] < box);
      verify(std::abs(p.PhysicalVelocity[d] - e.v[d]) <= 1e-5 * (1.0 + std::abs(e.v[d])));
    }
    verify(std::abs(p.Mass - e.m) <= 1e-6 * e.m);
#ifndef DM_ONLY
    verify(p.Type == e.type);
#endif
  }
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

/* Tests ---------------------------------------------------------------------- */
#ifdef DM_ONLY
const bool WITH_STARS = false;
#else
const bool WITH_STARS = true;
#endif

void TestGadgetLayout(MpiWorker_t &world, const std::string &base)
{
  const std::string dir = base + "/gadget";
  auto parts = GadgetParticles(WITH_STARS);
  if (world.rank() == 0)
  {
    MakeDir(dir);
    MakeDir(dir + "/snapdir_003");
    WriteGadgetSnapshot(dir, 3, parts);
  }
  MPI_Barrier(world.Communicator);

  GadgetConfig(dir, WITH_STARS);
  ParticleSnapshot_t snap(world, 3);
  verify(std::abs(snap.Cosmology.ScaleFactor - G_A) < 1e-6);
  verify(std::abs(snap.Cosmology.OmegaM0 - 0.3) < 1e-6);
  verify(snap.NumberOfParticlesOnAllNodes == static_cast<HBTInt>(parts.size()));
  CheckParticles(GatherParticles(world, snap), parts, 20.0);

  /* Same particles on every number of ranks */
  for (int np = 1; np <= world.size(); np++)
  {
    MPI_Comm sub;
    MPI_Comm_split(world.Communicator, world.rank() < np ? 1 : MPI_UNDEFINED, world.rank(), &sub);
    if (sub != MPI_COMM_NULL)
    {
      MpiWorker_t sub_world(sub);
      GadgetConfig(dir, WITH_STARS);
      ParticleSnapshot_t s(sub_world, 3);
      CheckParticles(GatherParticles(sub_world, s), parts, 20.0);
      MPI_Comm_free(&sub);
    }
    MPI_Barrier(world.Communicator);
  }
}

void TestSwiftLayout(MpiWorker_t &world, const std::string &base)
{
  const std::string dir = base + "/swift";
  auto parts = SwiftParticles();
  if (world.rank() == 0)
  {
    MakeDir(dir);
    WriteSwiftSnapshot(dir + "/swift_0012.hdf5", parts);
  }
  MPI_Barrier(world.Communicator);
  SwiftConfig(dir);
  ParticleSnapshot_t snap(world, 12);
  verify(std::abs(snap.Cosmology.ScaleFactor - S_A) < 1e-6);
  verify(std::abs(snap.Cosmology.OmegaLambda0 - 0.693) < 1e-6);
  CheckParticles(GatherParticles(world, snap), parts, S_BOX_MPC * S_H);
}

void TestErrors(MpiWorker_t &world, const std::string &base)
{
  const std::string dir = base + "/errors";
  auto parts = SwiftParticles();
  auto write = [&](const std::string &name, int pos_cols, bool mass, bool short_vel) {
    hid_t file = H5Fcreate((dir + "/" + name).c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    WriteAttr(file, "Cosmology", "Scale-factor", {S_A});
    WriteAttr(file, "Cosmology", "Omega_m", {0.307});
    WriteAttr(file, "Cosmology", "h", {S_H});
    WriteType(file, "DMParticles", parts, mass, false, pos_cols);
    if (short_vel)
    {
      H5Ldelete(file, "DMParticles/Velocities", H5P_DEFAULT);
      std::vector<double> v(3 * 5, 1.0);
      WriteDataset(file, "DMParticles/Velocities", H5T_IEEE_F32LE, H5T_NATIVE_DOUBLE, v.data(), 5, 3);
    }
    H5Fclose(file);
  };
  if (world.rank() == 0)
  {
    MakeDir(dir);
    write("swift_0001.hdf5", 2, true, false);  // positions (N, 2)
    write("swift_0002.hdf5", 3, false, false); // no masses, no mass table
    write("swift_0003.hdf5", 3, true, true);   // velocities with 5 rows
    write("swift_0004.hdf5", 3, true, false);  // valid, used for setting errors
  }
  MPI_Barrier(world.Communicator);

  SwiftConfig(dir);
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 1); }, "DMParticles/Coordinates", "shape (40, 2)");
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 2); }, "No mass for particle type 1",
                         "SnapshotMassTableAttribute is not set");
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 3); }, "DMParticles/Velocities", "has 5 rows");
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 99); }, "swift_0099.hdf5");

  SwiftConfig(dir);
  HBTConfig.SnapshotScaleFactor = "/Header@Time";
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 4); }, "SnapshotScaleFactor", "/Header@Time");

  SwiftConfig(dir);
  HBTConfig.SnapshotPositionDataset = "Positions";
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 4); }, "Missing dataset 'DMParticles/Positions'");

  SwiftConfig(dir);
  HBTConfig.SnapshotBoxSize = "3.0"; // 3 Mpc * h != BoxSize
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 4); }, "Box size mismatch");

  SwiftConfig(dir);
  HBTConfig.SnapshotFileNamePattern = "swift_{snap}.hdf5";
  VerifyThrowsContaining([&]() { ParticleSnapshot_t s(world, 4); }, "Unknown placeholder");
}

void WriteConfig(const std::string &path, const std::string &dir, const std::string &extra)
{
  std::ofstream ofs(path, std::ios::trunc);
  verify(ofs.is_open());
  ofs << "SnapshotPath " << dir << "\nHaloPath " << dir << "\nSubhaloPath " << dir
      << "\nMaxSnapshotIndex 2\nBoxSize 20\nSofteningHalo 0.001\nSnapshotFormat generic_hdf5\n"
      << extra;
}

void TestConfig(MpiWorker_t &world, const std::string &base)
{
  if (world.rank() == 0)
  {
    const std::string cfg = base + "/generic_test.conf";
    /* SnapshotFileBase is not needed */
    WriteConfig(cfg, base,
                "SnapshotFileNamePattern snap_{snapshot:3}.{file}.hdf5\n"
                "SnapshotParticleTypes 1\nSnapshotParticleGroups DarkMatter\nSnapshotTypeIdOffsets 7\n"
                "SnapshotIdDataset IDs\nSnapshotPositionDataset Pos\nSnapshotVelocityDataset Vel\n"
                "SnapshotMassDataset Mass\nSnapshotMassTableAttribute /Header@MassTable\n"
                "SnapshotScaleFactor 0.5\nSnapshotOmegaM0 Cosmo@Om\nSnapshotOmegaLambda0 Cosmo@OL\n"
                "SnapshotHubbleParam 0.7\nSnapshotBoxSize /Header@BoxSize\n"
                "SnapshotLengthFactor 0.001\nSnapshotLengthHExponent 0\nSnapshotVelocityAExponent 0.5\n"
                "SnapshotMassFactor 2\nSnapshotMassHExponent -1\n");
    Parameter_t p;
    p.ParseConfigFile(cfg.c_str());
    verify(p.SnapshotFileNamePattern == "snap_{snapshot:3}.{file}.hdf5");
    verify(p.SnapshotParticleGroups.size() == 1 && p.SnapshotParticleGroups[0] == "DarkMatter");
    verify(p.SnapshotTypeIdOffsets.size() == 1 && p.SnapshotTypeIdOffsets[0] == 7);
    verify(p.SnapshotIdDataset == "IDs" && p.SnapshotPositionDataset == "Pos" && p.SnapshotVelocityDataset == "Vel");
    verify(p.SnapshotMassDataset == "Mass" && p.SnapshotMassTableAttribute == "/Header@MassTable");
    verify(p.SnapshotScaleFactor == "0.5" && p.SnapshotOmegaM0 == "Cosmo@Om" && p.SnapshotHubbleParam == "0.7");
    verify(p.SnapshotLengthFactor == 0.001 && p.SnapshotVelocityAExponent == 0.5);
    verify(p.SnapshotMassFactor == 2 && p.SnapshotMassHExponent == -1);

    WriteConfig(cfg, base, "SnapshotParticleTypes 1\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t q;
        q.ParseConfigFile(cfg.c_str());
      },
      "SnapshotFileNamePattern");
    WriteConfig(cfg, base, "SnapshotFileNamePattern s.hdf5\nSnapshotParticleTypes 9\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t q;
        q.ParseConfigFile(cfg.c_str());
      },
      "type 9");
    WriteConfig(cfg, base, "SnapshotFileNamePattern s.hdf5\nSnapshotParticleGroups A B\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t q;
        q.ParseConfigFile(cfg.c_str());
      },
      "SnapshotParticleGroups");
#ifdef DM_ONLY
    WriteConfig(cfg, base, "SnapshotFileNamePattern s.hdf5\nSnapshotParticleTypes 1 4\n");
    VerifyThrowsContaining(
      [&]() {
        Parameter_t q;
        q.ParseConfigFile(cfg.c_str());
      },
      "dark-matter-only build");
#endif

    verify(std::abs(GenericHdf5IO::ConversionFactor(2.0, 0.5, -1.0, 0.25, 0.5) - 2.0) < 1e-12);
  }
  MPI_Barrier(world.Communicator);

  /* The keys reach every rank */
  if (world.rank() == 0)
  {
    HBTConfig = Parameter_t();
    HBTConfig.SnapshotFileNamePattern = "x_{snapshot}.h5";
    HBTConfig.SnapshotParticleTypes = {0, 1, 4};
    HBTConfig.SnapshotParticleGroups = {"Gas", "DM", "Stars"};
    HBTConfig.SnapshotTypeIdOffsets = {0, 0, 99};
    HBTConfig.SnapshotScaleFactor = "Hdr@a";
    HBTConfig.SnapshotVelocityAExponent = 0.5;
    HBTConfig.SnapshotMassHExponent = -1;
  }
  HBTConfig.BroadCast(world, 0);
  verify(HBTConfig.SnapshotFileNamePattern == "x_{snapshot}.h5");
  verify(HBTConfig.SnapshotParticleTypes.size() == 3 && HBTConfig.SnapshotParticleTypes[2] == 4);
  verify(HBTConfig.SnapshotParticleGroups.size() == 3 && HBTConfig.SnapshotParticleGroups[1] == "DM");
  verify(HBTConfig.SnapshotTypeIdOffsets.size() == 3 && HBTConfig.SnapshotTypeIdOffsets[2] == 99);
  verify(HBTConfig.SnapshotScaleFactor == "Hdr@a");
  verify(HBTConfig.SnapshotVelocityAExponent == 0.5 && HBTConfig.SnapshotMassHExponent == -1);
}

} // namespace

int main(int argc, char *argv[])
{
  MPI_Init(&argc, &argv);
  MpiWorker_t world(MPI_COMM_WORLD);
  std::string exe = (argc > 0 && argv[0]) ? argv[0] : "";
  size_t slash = exe.find_last_of('/');
  std::string base =
    (argc > 1) ? argv[1] : ((slash != std::string::npos ? exe.substr(0, slash) : ".") + "/generic_hdf5_test_data");
  if (world.rank() == 0)
    MakeDir(base);
  MPI_Barrier(world.Communicator);

  TestGadgetLayout(world, base);
  TestSwiftLayout(world, base);
  TestErrors(world, base);
  TestConfig(world, base);

  MPI_Finalize();
  return 0;
}
