/* Reader for FoF group memberships stored as per-particle HDF5 datasets.
 *
 * GroupFileFormat membership_hdf5
 *
 * For each snapshot, HBT-HERONS reads one or more HDF5 files that list, for
 * every particle in a FoF group, its particle ID and the ID of its group, as two
 * 1D integer datasets of equal length. The file names, dataset names and the
 * value marking "no group" are set in the configuration file, so catalogues
 * written by any FoF code can be read without conversion:
 *
 *   GroupFileNamePattern     fof_{snapshot:3}.hdf5     (relative to HaloPath)
 *   GroupParticleIdDatasets  ParticleIDs               (one or more datasets)
 *   GroupIdDatasets          GroupIDs                  (same number, same order)
 *   GroupNullIdAttribute     NullGroupID               ("[object]@name", or none)
 *   GroupNullId              -1                        (used if the attribute is absent)
 *
 * The file name pattern understands {snapshot}, {snapshot:N} (zero-padded to N
 * digits), {name} (the snapshotlist.txt entry) and {file} (file number, for
 * catalogues split into several files: files 0, 1, ... are read until one is
 * missing).
 *
 * Rows can be in any order and need not include ungrouped particles. Every
 * particle ID must be present in the loaded particle snapshot and appear at most
 * once; otherwise the run stops with an error naming the ID.
 */

#ifndef MEMBERSHIP_IO_INCLUDED
#define MEMBERSHIP_IO_INCLUDED

#include <string>
#include <vector>

#include "../../halo.h"
#include "../../mpi_wrapper.h"
#include "../../snapshot.h"

namespace MembershipIO
{

bool IsMembershipGroup(const std::string &GroupFileFormat);

/* Expands {snapshot}, {snapshot:N}, {name} and {file} in a file name pattern.
 * file_index < 0 means the pattern must not contain {file}. uses_file is set to
 * whether the pattern contains {file}. Throws std::invalid_argument on an
 * unknown or malformed placeholder. */
std::string ExpandFileNamePattern(const std::string &pattern, int snapshot_id, const std::string &snapshot_name,
                                  int file_index, bool &uses_file);

/* Splits "[object]@name" into the object path ("/" if empty) and the attribute
 * name. A specification without '@' names an attribute of the file root. */
void ParseAttributeSpec(const std::string &spec, std::string &object, std::string &name);

class MembershipReader_t
{
public:
  void LoadGroups(MpiWorker_t &world, const ParticleSnapshot_t &partsnap, std::vector<Halo_t> &Halos);
};

} // namespace MembershipIO

#endif // MEMBERSHIP_IO_INCLUDED
