#include <cmath>

#include "config_parser.h"
#include "subhalo.h"
#include "verify.h"

int main()
{
  HBTConfig.PeriodicBoundaryOn = false;

  Subhalo_t sub;
  sub.Nbound = 3;
  sub.Mbound = 3.0f;
  sub.Particles.resize(3);

  // Particle 0 is offset (e.g. a non-tracer gas particle); particle 1 is the most-bound tracer
  sub.Particles[0].ComovingPosition = {1., 0., 0.};
  sub.Particles[0].Mass = 1.;
  sub.Particles[1].ComovingPosition = {0., 0., 0.};
  sub.Particles[1].Mass = 1.;
  sub.Particles[2].ComovingPosition = {-1., 0., 0.};
  sub.Particles[2].Mass = 1.;
  sub.ComovingMostBoundPosition = sub.Particles[1].ComovingPosition;

  sub.CalculateShape();

  for (int i = 0; i < 6; i++)
  {
    verify(std::isfinite(sub.InertialTensor[i]));
    verify(std::isfinite(sub.InertialTensorWeighted[i]));
  }
  // Particle 0 and particle 2 both contribute 1^2 / 3 -> 2/3
  verify(std::fabs(sub.InertialTensor[0] - (2.0f / 3.0f)) < 1e-5f);
  verify(std::fabs(sub.InertialTensorWeighted[0] - (2.0f / 3.0f)) < 1e-5f);

  return 0;
}
