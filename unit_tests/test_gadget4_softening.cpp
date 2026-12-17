#include <cstdio>
#include <sys/stat.h>
#include <unistd.h>
#include "config_parser.h"
#include "io/gadget_io/gadget4_io.h"
#include "verify.h"

// Empty files exercise the public reader without requiring simulation data.
static void make_files()
{
  verify(mkdir("gadget4_softening", 0700) == 0);
  hid_t f = H5Fcreate("gadget4_softening/snap_007.hdf5", H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
  for (auto name : {"Header", "Parameters"})
    verify(H5Gclose(H5Gcreate2(f, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)) >= 0);
  int one = 1, zero = 0, counts[TypeMax] = {};
  double mass[TypeMax] = {};
  verify(H5LTset_attribute_int(f, "Header", "NumFilesPerSnapshot", &one, 1) >= 0);
  verify(H5LTset_attribute_double(f, "Header", "MassTable", mass, TypeMax) >= 0);
  for (auto name : {"NumPart_ThisFile", "NumPart_Total"})
    verify(H5LTset_attribute_int(f, "Header", name, counts, TypeMax) >= 0);
  auto scalar = [&](const char *group, const char *name, double value) {
    verify(H5LTset_attribute_double(f, group, name, &value, 1) >= 0);
  };
  scalar("Header", "BoxSize", 100);
  scalar("Header", "Time", 1);
  scalar("Parameters", "Omega0", 0.3);
  scalar("Parameters", "OmegaLambda", 0.7);
  scalar("Parameters", "UnitLength_in_cm", 3.08567758e24);
  scalar("Parameters", "UnitMass_in_g", 1.98841e43);
  scalar("Parameters", "UnitVelocity_in_cm_per_s", 1e5);
  verify(H5LTset_attribute_int(f, "Parameters", "SofteningClassOfPartType1", &one, 1) >= 0);
  scalar("Parameters", "SofteningComovingClass1", 0.5);
  scalar("Parameters", "SofteningMaxPhysClass1", 0.125);
  H5Fclose(f);

  f = H5Fcreate("gadget4_softening/fof_tab_007.hdf5", H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
  verify(H5Gclose(H5Gcreate2(f, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)) >= 0);
  verify(H5LTset_attribute_int(f, "Header", "NumFiles", &one, 1) >= 0);
  for (auto name : {"Ngroups_ThisFile", "Ngroups_Total", "Nids_Total"})
    verify(H5LTset_attribute_int(f, "Header", name, &zero, 1) >= 0);
  H5Fclose(f);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  {
    MpiWorker_t world(MPI_COMM_WORLD);
    if (world.rank() == 0)
      make_files();
    MPI_Barrier(world.Communicator);
    HBTConfig.SnapshotPath = HBTConfig.HaloPath = "gadget4_softening";
    HBTConfig.SnapshotFileBase = "snap";
    HBTConfig.SnapshotDirBase.clear();
    HBTConfig.MaxConcurrentIO = world.size();
    Gadget4Reader::Gadget4Reader_t reader;
    std::vector<Particle_t> particles;
    Cosmology_t cosmology;
    reader.LoadSnapshot(world, 7, particles, cosmology);
    MPI_Barrier(world.Communicator);
    if (world.rank() == 0)
    {
      std::remove("gadget4_softening/snap_007.hdf5");
      std::remove("gadget4_softening/fof_tab_007.hdf5");
      rmdir("gadget4_softening");
    }
    verify(HBTConfig.SofteningHalo == 0.5);
    verify(HBTConfig.MaxPhysicalSofteningHalo == 0.125);
  }
  MPI_Finalize();
  return 0;
}
