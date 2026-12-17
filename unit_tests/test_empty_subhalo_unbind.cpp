#include "config_parser.h"
#include "snapshot.h"
#include "subhalo.h"
#include "verify.h"

int main()
{
  HBTConfig.MinSnapshotIndex = 0;
  HBTConfig.MaxSnapshotIndex = 10;

  ParticleSnapshot_t snap;
  snap.SetSnapshotIndex(7);

  Subhalo_t sub;
  sub.SnapshotOfBirth = 2;
  sub.SnapshotOfDeath = SpecialConst::NullSnapshotId;
  sub.Nbound = 50;
  sub.SpecificSelfPotentialEnergy = -10.f;
  sub.SpecificSelfKineticEnergy = 5.f;
  sub.ComovingMostBoundPosition = {1., 2., 3.};
  sub.PhysicalMostBoundVelocity = {4., 5., 6.};
  sub.Particles.clear();

  sub.Unbind(snap);

  verify(sub.Nbound == 0);
  verify(sub.SnapshotOfDeath == 7);
  verify(sub.SpecificSelfPotentialEnergy == 0.f);
  verify(sub.SpecificSelfKineticEnergy == 0.f);
  verify(sub.ComovingAveragePosition[0] == 1. && sub.ComovingAveragePosition[1] == 2. &&
         sub.ComovingAveragePosition[2] == 3.);

  // A later empty snapshot must preserve the original death epoch.
  snap.SetSnapshotIndex(8);
  sub.Unbind(snap);
  verify(sub.SnapshotOfDeath == 7);
  return 0;
}
