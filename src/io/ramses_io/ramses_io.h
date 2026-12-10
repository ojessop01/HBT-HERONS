/* Reader for the dark matter particles of cosmological RAMSES outputs.
 *
 * SnapshotFormat ramses
 *
 * RAMSES does not write FoF groups; use GroupFileFormat membership_hdf5 with
 * group files written by an external FoF finder (see docs/running/ramses.md).
 */

#ifndef RAMSES_IO_INCLUDED
#define RAMSES_IO_INCLUDED

#include <cstdint>
#include <string>
#include <vector>

#include "../../mpi_wrapper.h"
#include "../../snapshot.h"

namespace RamsesIO
{
/* Physical constants matching RAMSES amr/constants.f90:
 *   line 34: Mpc2cm = 3.0856776d+24  [cm]
 *   line 24: M_sun  = 1.9891000d+33  [g]  (IAU value used by RAMSES)
 *   1 km/s = 1.0e5 cm/s
 */
constexpr double RAMSES_MPC_CM = 3.0856776e24;
constexpr double RAMSES_MSUN_G = 1.9891000e33;
constexpr double RAMSES_KM_CM = 1.0e5;

struct RamsesInfo_t
{
  int ncpu = 0;
  int ndim = 0;
  int levelmin = 0;
  int levelmax = 0;
  double boxlen = 0.0;
  double time = 0.0;
  double aexp = 0.0;
  double H0 = 0.0;
  double omega_m = 0.0;
  double omega_l = 0.0;
  double omega_k = 0.0;
  double omega_b = 0.0;
  double unit_l = 0.0;
  double unit_d = 0.0;
  double unit_t = 0.0;
  bool has_omega_k = false;
};

struct RamsesColumn_t
{
  int ivar = 0;
  std::string name;
  char type_code = '\0';
  int elem_size = 0;
};

class RamsesReader_t
{
public:
  void LoadSnapshot(MpiWorker_t &world, int snapshotId, std::vector<Particle_t> &Particles, Cosmology_t &Cosmology);
};

/* Helper exposed for unit testing the float-precision check on deep AMR zooms. */
bool CheckFloatPrecisionWarningNeeded(double box_size, int levelmax, double &ulp_center, double &finest_cell);

} // namespace RamsesIO

#endif // RAMSES_IO_INCLUDED
