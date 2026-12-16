#include <cmath>
#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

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
    const std::string base = "test_write_energies_tmp";
    HBTConfig.SubhaloPath = base;
    HBTConfig.MinSnapshotIndex = 0;
    HBTConfig.MaxSnapshotIndex = 0;
    HBTConfig.MaxConcurrentIO = world.size();
    HBTConfig.SaveBoundParticleBindingEnergies = true;
    HBTConfig.SaveBoundParticlePotentialEnergies = true;
    if (world.rank() == 0)
      mkdir(base.c_str(), 0755);
    MPI_Barrier(world.Communicator);

    SubhaloSnapshot_t snap;
    snap.SetSnapshotIndex(0);
    snap.Subhalos.resize(1);
    snap.Subhalos[0].Nbound = 3;
    snap.Subhalos[0].Particles.resize(3);
    snap.Subhalos[0].ParticleBindingEnergies = {-3.5f, -2.25f, -1.125f};
    snap.Subhalos[0].ParticlePotentialEnergies = {-5.5f, -4.25f, -3.125f};
    snap.Save(world);
    verify(snap.Subhalos[0].ParticleBindingEnergies.empty());
    verify(snap.Subhalos[0].ParticlePotentialEnergies.empty());

    std::string sub_file, src_file;
    snap.GetSubFileName(sub_file, world.rank());
    snap.GetSubFileName(src_file, world.rank(), "Src");
    hid_t f = H5Fopen(sub_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t vtype = H5Tvlen_create(H5T_NATIVE_FLOAT);
    hvl_t vl;
    for (const char *name : {"BindingEnergies", "PotentialEnergies"})
    {
      hid_t dset = H5Dopen2(f, name, H5P_DEFAULT);
      verify(H5Dread(dset, vtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &vl) >= 0);
      verify(vl.len == 3);
      float *v = static_cast<float *>(vl.p);
      float shift = (std::string(name) == "BindingEnergies") ? 0.f : -2.f;
      verify(std::fabs(v[0] - (-3.5f + shift)) < 1e-6f && std::fabs(v[2] - (-1.125f + shift)) < 1e-6f);
      ReclaimVlenData(dset, vtype, &vl);
      H5Dclose(dset);
    }
    H5Tclose(vtype);
    H5Fclose(f);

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
