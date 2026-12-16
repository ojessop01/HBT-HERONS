#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "config_parser.h"
#include "hdf_wrapper.h"
#include "mpi_wrapper.h"
#include "subhalo.h"
#include "verify.h"

static void test_attribute_helpers(const std::string &path)
{
  hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  verify(file >= 0);

  writeStringAttribute(file, "hello_hbt", "TestString");

  std::string out = "initial";
  ReadAttribute(file, ".", "TestString", out);
  verify(out == "hello_hbt");

  // Suppress expected HDF5 error output when reading a missing attribute
  H5E_auto2_t old_func = nullptr;
  void *old_client_data = nullptr;
  H5Eget_auto2(H5E_DEFAULT, &old_func, &old_client_data);
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

  out = "unchanged";
  bool threw = false;
  try
  {
    ReadAttribute(file, ".", "DoesNotExist", out);
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw);
  verify(out == "unchanged");

  int attr_val = 42;
  threw = false;
  try
  {
    ReadAttribute(file, ".", "DoesNotExistInt", H5T_NATIVE_INT, &attr_val);
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw);

  H5Eset_auto2(H5E_DEFAULT, old_func, old_client_data);
  H5Fclose(file);
  std::remove(path.c_str());
}

static void test_subhalo_roundtrip(MpiWorker_t &world, const std::string &base_dir)
{
  HBTConfig.SubhaloPath = base_dir;
  HBTConfig.MinSnapshotIndex = 0;
  HBTConfig.MaxSnapshotIndex = 0;
  HBTConfig.MaxConcurrentIO = world.size();
  HBTConfig.SaveBoundParticleProperties = true;
  HBTConfig.SaveBoundParticleBindingEnergies = true;
  HBTConfig.SaveBoundParticlePotentialEnergies = true;
  HBTConfig.LengthInMpch = 1.0;
  HBTConfig.MassInMsunh = 1.0;
  HBTConfig.VelInKmS = 1.0;

  if (world.rank() == 0)
    mkdir(base_dir.c_str(), 0755);
  MPI_Barrier(world.Communicator);

  const HBTInt base_id = static_cast<HBTInt>(world.rank()) * 100 + 10;
  std::string sub_file_0;
  std::string src_file_0;
  std::string sub_dir;

  {
    SubhaloSnapshot_t snap;
    snap.SetSnapshotIndex(0);
    snap.Cosmology.Set(1.0, 0.3, 0.7);
    snap.Subhalos.resize(2);

    // Subhalo 0: 3 bound particles out of 4 total, with energies and nested subhalo
    auto &s0 = snap.Subhalos[0];
    s0.TrackId = world.rank() * 2;
    s0.Nbound = 3;
    s0.Particles.resize(4);
    s0.ParticleBindingEnergies = {-3.5f, -2.25f, -1.125f, 0.5f};
    s0.ParticlePotentialEnergies = {-5.5f, -4.25f, -3.125f, -0.5f};
    s0.NestedSubhalos = {world.rank() * 2 + 1};
    for (int i = 0; i < 4; i++)
    {
      auto &p = s0.Particles[i];
      p.Id = base_id + i;
      p.ComovingPosition = {static_cast<HBTReal>(1.0 + i), static_cast<HBTReal>(2.0 + i),
                            static_cast<HBTReal>(3.0 + i)};
      p.PhysicalVelocity = {static_cast<HBTVelType>(10.0 + i), static_cast<HBTVelType>(-20.0 - i),
                            static_cast<HBTVelType>(30.0 + i)};
      p.Mass = static_cast<HBTMassType>(0.25 * (i + 1));
#ifndef DM_ONLY
      p.Type = TypeDM;
#ifdef HAS_THERMAL_ENERGY
      p.InternalEnergy = 0;
#endif
#endif
    }

    // Subhalo 1: empty (0 bound particles, empty NestedSubhalos)
    auto &s1 = snap.Subhalos[1];
    s1.TrackId = world.rank() * 2 + 1;
    s1.Nbound = 0;

    snap.Save(world);

    // Binding/potential energy vectors should have been freed after writing
    verify(s0.ParticleBindingEnergies.empty());
    verify(s0.ParticlePotentialEnergies.empty());

    snap.GetSubFileName(sub_file_0, world.rank());
    snap.GetSubFileName(src_file_0, world.rank(), "Src");
    sub_dir = snap.GetSubDir();
  }

  // Inspect written datasets directly in HDF5
  {
    hid_t file = H5Fopen(sub_file_0.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    verify(file >= 0);

    // Check BindingEnergies (regression test for freeing before writeHDFmatrix)
    {
      hid_t dset = H5Dopen2(file, "BindingEnergies", H5P_DEFAULT);
      hid_t vtype = H5Tvlen_create(H5T_NATIVE_FLOAT);
      std::vector<hvl_t> vl(2);
      verify(H5Dread(dset, vtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, vl.data()) >= 0);
      verify(vl[0].len == 3);
      float *vals = static_cast<float *>(vl[0].p);
      verify(std::fabs(vals[0] - (-3.5f)) < 1e-6f);
      verify(std::fabs(vals[1] - (-2.25f)) < 1e-6f);
      verify(std::fabs(vals[2] - (-1.125f)) < 1e-6f);
      verify(vl[1].len == 0);
      verify(ReclaimVlenData(dset, vtype, vl.data()) >= 0);
      H5Tclose(vtype);
      H5Dclose(dset);
    }

    // Check PotentialEnergies
    {
      hid_t dset = H5Dopen2(file, "PotentialEnergies", H5P_DEFAULT);
      hid_t vtype = H5Tvlen_create(H5T_NATIVE_FLOAT);
      std::vector<hvl_t> vl(2);
      verify(H5Dread(dset, vtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, vl.data()) >= 0);
      verify(vl[0].len == 3);
      float *vals = static_cast<float *>(vl[0].p);
      verify(std::fabs(vals[0] - (-5.5f)) < 1e-6f);
      verify(std::fabs(vals[1] - (-4.25f)) < 1e-6f);
      verify(std::fabs(vals[2] - (-3.125f)) < 1e-6f);
      verify(vl[1].len == 0);
      verify(ReclaimVlenData(dset, vtype, vl.data()) >= 0);
      H5Tclose(vtype);
      H5Dclose(dset);
    }

    // Check ParticleProperties (regression test for HBT_REAL4_VEL / HBT_REAL4_MASS mismatch)
    {
      struct ReadParticle
      {
        double ComovingPosition[3];
        double PhysicalVelocity[3];
        double Mass;
      };
      hsize_t dim3 = 3;
      hid_t t_vec3 = H5Tarray_create2(H5T_NATIVE_DOUBLE, 1, &dim3);
      hid_t t_part = H5Tcreate(H5T_COMPOUND, sizeof(ReadParticle));
      H5Tinsert(t_part, "ComovingPosition", HOFFSET(ReadParticle, ComovingPosition), t_vec3);
      H5Tinsert(t_part, "PhysicalVelocity", HOFFSET(ReadParticle, PhysicalVelocity), t_vec3);
      H5Tinsert(t_part, "Mass", HOFFSET(ReadParticle, Mass), H5T_NATIVE_DOUBLE);
      hid_t vtype = H5Tvlen_create(t_part);

      hid_t dset = H5Dopen2(file, "ParticleProperties", H5P_DEFAULT);
      std::vector<hvl_t> vl(2);
      verify(H5Dread(dset, vtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, vl.data()) >= 0);
      verify(vl[0].len == 3);
      ReadParticle *parts = static_cast<ReadParticle *>(vl[0].p);
      for (int i = 0; i < 3; i++)
      {
        verify(std::fabs(parts[i].ComovingPosition[0] - (1.0 + i)) < 1e-5);
        verify(std::fabs(parts[i].ComovingPosition[1] - (2.0 + i)) < 1e-5);
        verify(std::fabs(parts[i].ComovingPosition[2] - (3.0 + i)) < 1e-5);
        verify(std::fabs(parts[i].PhysicalVelocity[0] - (10.0 + i)) < 1e-5);
        verify(std::fabs(parts[i].PhysicalVelocity[1] - (-20.0 - i)) < 1e-5);
        verify(std::fabs(parts[i].PhysicalVelocity[2] - (30.0 + i)) < 1e-5);
        verify(std::fabs(parts[i].Mass - 0.25 * (i + 1)) < 1e-5);
      }
      verify(ReclaimVlenData(dset, vtype, vl.data()) >= 0);
      H5Tclose(vtype);
      H5Tclose(t_part);
      H5Tclose(t_vec3);
      H5Dclose(dset);
    }

    H5Fclose(file);
  }

  // Round-trip Load (SubParticles and SrcParticles)
  {
    SubhaloSnapshot_t loaded;
    loaded.Load(world, 0, SubReaderDepth_t::SubParticles);
    verify(loaded.Subhalos.size() == 2);
    verify(loaded.Subhalos[0].Nbound == 3);
    verify(loaded.Subhalos[0].Particles.size() == 3);
    for (int i = 0; i < 3; i++)
      verify(loaded.Subhalos[0].Particles[i].Id == base_id + i);
    verify(loaded.Subhalos[0].NestedSubhalos.size() == 1);
    verify(loaded.Subhalos[0].NestedSubhalos[0] == world.rank() * 2 + 1);
    verify(loaded.Subhalos[1].Nbound == 0);
    verify(loaded.Subhalos[1].NestedSubhalos.empty());
  }

  {
    SubhaloSnapshot_t loaded_src;
    loaded_src.Load(world, 0, SubReaderDepth_t::SrcParticles);
    verify(loaded_src.Subhalos.size() == 2);
    verify(loaded_src.Subhalos[0].Particles.size() == 4);
    for (int i = 0; i < 4; i++)
      verify(loaded_src.Subhalos[0].Particles[i].Id == base_id + i);
  }

  // Verify no HDF5 file handles were leaked
  verify(H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_FILE) == 0);

  MPI_Barrier(world.Communicator);
  std::remove(sub_file_0.c_str());
  std::remove(src_file_0.c_str());
  MPI_Barrier(world.Communicator);
  if (world.rank() == 0)
  {
    rmdir(sub_dir.c_str());
    rmdir(base_dir.c_str());
  }
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MpiWorker_t world(MPI_COMM_WORLD);

  if (world.rank() == 0)
    test_attribute_helpers("test_hdf5_io_attr.hdf5");
  MPI_Barrier(world.Communicator);

  test_subhalo_roundtrip(world, "test_hdf5_io_tmp");

  MPI_Finalize();
  return 0;
}
