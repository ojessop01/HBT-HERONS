#include <cmath>

#include "config_parser.h"
#include "subhalo.h"
#include "verify.h"

int main()
{
  HBTConfig.PeriodicBoundaryOn = false;
  HBTConfig.SubCoreSizeMin = 4;
  HBTConfig.SubCoreSizeFactor = 0.0;
  HBTConfig.MergerCriterionSymmetric = true;

  // Identical positions and large identical velocities -> zero variance without NaN
  Subhalo_t s1, s2;
  s1.Nbound = 4;
  s1.Particles.resize(4);
  for (int i = 0; i < 4; i++)
  {
    s1.Particles[i].ComovingPosition = {100.0f, 200.0f, 300.0f};
    s1.Particles[i].PhysicalVelocity = {1234.5f, -5678.9f, 9012.3f};
    s1.Particles[i].Mass = 1.0f;
#ifndef DM_ONLY
    s1.Particles[i].Type = TypeDM;
#endif
  }
  s1.GetCorePhaseSpaceProperties();
  verify(std::isfinite(s1.CoreComovingSigmaR) && s1.CoreComovingSigmaR == 0.0f);
  verify(std::isfinite(s1.CorePhysicalSigmaV) && s1.CorePhysicalSigmaV == 0.0f);

  // Coincident zero-dispersion cores -> distance 0 (not NaN)
  s2 = s1;
  float d_same = s1.PhaseSpaceDistance(s2);
  verify(!std::isnan(d_same) && d_same == 0.0f);

  // Separated zero-dispersion cores -> +inf (not NaN)
  s2.CoreComovingPosition[0] += 1.0f;
  float d_diff = s1.PhaseSpaceDistance(s2);
  verify(!std::isnan(d_diff) && std::isinf(d_diff) && d_diff > 0.0f);

  return 0;
}
