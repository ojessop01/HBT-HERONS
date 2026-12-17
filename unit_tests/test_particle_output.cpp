#include <cmath>
#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include "config_parser.h"
#include "hdf_wrapper.h"
#include "mpi_wrapper.h"
#include "subhalo.h"
#include "verify.h"

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  {
    MpiWorker_t world(MPI_COMM_WORLD);
    const std::string base = "test_particle_output_tmp";
    HBTConfig.SubhaloPath = base;
    HBTConfig.MinSnapshotIndex = HBTConfig.MaxSnapshotIndex = 0;
    HBTConfig.MaxConcurrentIO = world.size();
    HBTConfig.SaveBoundParticleProperties = true;
    if (world.rank() == 0)
      mkdir(base.c_str(), 0755);
    MPI_Barrier(world.Communicator);

    SubhaloSnapshot_t snap;
    snap.SetSnapshotIndex(0);
    snap.Subhalos.resize(1);
    auto &sub = snap.Subhalos[0];
    sub.Nbound = 2;
    sub.Particles.resize(3); // One additional source particle.
    for (int i = 0; i < 3; ++i)
    {
      auto &p = sub.Particles[i];
      p.Id = 71 + i;
      p.Mass = 1.25 + i;
      p.ComovingPosition = {0, 0, 0};
      p.PhysicalVelocity = {2, -3, 4};
#ifndef DM_ONLY
      p.Type = TypeDM;
#ifdef HAS_THERMAL_ENERGY
      p.InternalEnergy = 0;
#endif
#endif
    }
    snap.Save(world);
    std::string sub_file, src_file;
    snap.GetSubFileName(sub_file, world.rank());
    snap.GetSubFileName(src_file, world.rank(), "Src");

    // Read into independent native types so layout mistakes cannot cancel out.
    struct Properties
    {
      double velocity[3], mass;
    };
    hsize_t three = 3;
    hid_t xyz = H5Tarray_create2(H5T_NATIVE_DOUBLE, 1, &three);
    hid_t props = H5Tcreate(H5T_COMPOUND, sizeof(Properties));
    H5Tinsert(props, "PhysicalVelocity", HOFFSET(Properties, velocity), xyz);
    H5Tinsert(props, "Mass", HOFFSET(Properties, mass), H5T_NATIVE_DOUBLE);
    hid_t f = H5Fopen(sub_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t dataset = H5Dopen2(f, "ParticleProperties", H5P_DEFAULT);
    hid_t type = H5Tvlen_create(props);
    hvl_t row{};
    verify(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, &row) >= 0 && row.len == 2);
    auto values = static_cast<Properties *>(row.p);
    for (int i = 0; i < 2; ++i)
    {
      verify(values[i].mass == 1.25 + i);
      verify(values[i].velocity[0] == 2 && values[i].velocity[1] == -3 && values[i].velocity[2] == 4);
    }
    ReclaimVlenData(dataset, type, &row);
    H5Tclose(type);
    H5Tclose(props);
    H5Tclose(xyz);
    H5Dclose(dataset);
    H5Fclose(f);

    type = H5Tvlen_create(H5T_NATIVE_ULONG);
    for (bool source : {false, true})
    {
      f = H5Fopen((source ? src_file : sub_file).c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
      dataset = H5Dopen2(f, source ? "SrchaloParticles" : "SubhaloParticles", H5P_DEFAULT);
      verify(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, &row) >= 0);
      verify(row.len == (source ? 3 : 2));
      for (size_t i = 0; i < row.len; ++i)
        verify(static_cast<unsigned long *>(row.p)[i] == 71 + i);
      ReclaimVlenData(dataset, type, &row);
      H5Dclose(dataset);
      H5Fclose(f);
    }
    H5Tclose(type);
    MPI_Barrier(world.Communicator);
    std::remove(sub_file.c_str());
    std::remove(src_file.c_str());
    MPI_Barrier(world.Communicator);
    if (world.rank() == 0)
    {
      rmdir(snap.GetSubDir().c_str());
      rmdir(base.c_str());
    }
  }
  MPI_Finalize();
  return 0;
}
