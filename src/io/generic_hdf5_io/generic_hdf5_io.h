/* Reader for particle snapshots stored in HDF5 files of any layout.
 *
 * SnapshotFormat generic_hdf5
 *
 * The parameter file says where each quantity is stored and how to convert it
 * to HBT units, so most HDF5-based simulation codes (Gadget/AREPO-like,
 * SWIFT-like or custom layouts) can be read without writing code. Each particle
 * type t listed in SnapshotParticleTypes is read from the HDF5 group
 * SnapshotParticleGroups[i] (default PartType<t>) of every file:
 *
 *   SnapshotIdDataset, SnapshotPositionDataset (N x 3), SnapshotVelocityDataset (N x 3),
 *   SnapshotMassDataset (N; if absent, SnapshotMassTableAttribute[t] is used) and,
 *   for gas in builds with thermal unbinding, SnapshotInternalEnergyDataset.
 *
 * A group missing from a file means that file has no particles of that type.
 * Each quantity converts to HBT units as
 *
 *   value = raw * Snapshot<Q>Factor * a^Snapshot<Q>AExponent * h^Snapshot<Q>HExponent
 *
 * for Q in Length, Velocity, Mass, InternalEnergy. Positions must end up as
 * comoving positions and velocities as physical peculiar velocities. The
 * scale factor a, Omega_m, Omega_Lambda, h and (optionally, for a consistency
 * check) the box size are each given as a number or as an attribute
 * "[object]@name" of the first file. File names come from
 * SnapshotFileNamePattern ({snapshot}, {snapshot:N}, {name}, {file}), relative
 * to SnapshotPath.
 */

#ifndef GENERIC_HDF5_IO_INCLUDED
#define GENERIC_HDF5_IO_INCLUDED

#include <string>
#include <vector>

#include "../../mpi_wrapper.h"
#include "../../snapshot.h"

namespace GenericHdf5IO
{

/* raw * factor * a^a_exponent * h^h_exponent */
double ConversionFactor(double factor, double a_exponent, double h_exponent, double a, double h);

class GenericHdf5Reader_t
{
public:
  void LoadSnapshot(MpiWorker_t &world, int snapshotId, std::vector<Particle_t> &Particles, Cosmology_t &Cosmology);
};

} // namespace GenericHdf5IO

#endif // GENERIC_HDF5_IO_INCLUDED
