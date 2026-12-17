#include <vector>

#include "config_parser.h"
#include "snapshot.h"
#include "verify.h"

int main()
{
  PhysicalConst::G = 43.0071;
  PhysicalConst::H0 = 100.0;

  ParticleSnapshot_t snap;
  snap.Cosmology.Set(1.0, 0.3, 0.7);

  // Diffuse profile whose density never reaches 200 * rho_crit
  std::vector<RadMassVel_t> prof = {
    RadMassVel_t(1.0, 1e-6),
    RadMassVel_t(2.0, 2e-6),
  };

  float mvir = 12.34f;
  float rvir = 0.56f;
  snap.SphericalOverdensitySize(mvir, rvir, 200.0, prof);
  verify(mvir == 0.0f);
  verify(rvir == 0.0f);

  return 0;
}
