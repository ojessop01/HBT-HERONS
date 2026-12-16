#include <cmath>
#include <vector>

#include "config_parser.h"
#include "geometric_tree.h"
#include "mymath.h"
#include "snapshot.h"
#include "subhalo.h"
#include "verify.h"

class PointSnapshot_t : public Snapshot_t
{
  std::vector<HBTxyz> Pos;
  HBTxyz Zero = {0., 0., 0.};

public:
  PointSnapshot_t(std::vector<HBTxyz> pos) : Pos(std::move(pos))
  {
  }
  HBTInt size() const
  {
    return Pos.size();
  }
  const HBTxyz &GetComovingPosition(const HBTInt index) const
  {
    return Pos[index];
  }
  const HBTxyz GetPhysicalVelocity(const HBTInt index) const
  {
    return Zero;
  }
  HBTReal GetMass(const HBTInt index) const
  {
    return 1.0;
  }
};

int main(int argc, char *argv[])
{
  HBTConfig.BoxSize = 100.0;
  HBTConfig.BoxHalf = 50.0;
  HBTConfig.PeriodicBoundaryOn = true;
  HBTConfig.SofteningHalo = 0.01;
  HBTConfig.MaxPhysicalSofteningHalo = -1.0;
  HBTConfig.TreeNodeResolution = HBTConfig.SofteningHalo * 0.1;
  HBTConfig.TreeNodeResolutionHalf = HBTConfig.TreeNodeResolution * 0.5;
  PhysicalConst::G = 43.0071;
  PhysicalConst::H0 = 100.0;

  // 1. SphericalOverdensitySize zeroes M200/R200 when no shell exceeds overdensity
  {
    PointSnapshot_t snap({});
    snap.Cosmology.Set(1.0, 0.3, 0.7);
    std::vector<RadMassVel_t> prof = {RadMassVel_t(10.0, 1e-6), RadMassVel_t(20.0, 2e-6)};
    float m200 = 123.f, r200 = 456.f;
    snap.SphericalOverdensitySize(m200, r200, 200.0, prof);
    verify(m200 == 0.f);
    verify(r200 == 0.f);

    float m2 = 1.f, r2 = 2.f;
    std::vector<HBTReal> empty_r;
    snap.SphericalOverdensitySize2(m2, r2, 200.0, empty_r, 1.0);
    verify(m2 == 0.f);
    verify(r2 == 0.f);
  }

  // 2. CalculateShape does not produce NaNs when particles coincide with center
  {
    Subhalo_t sub;
    sub.Particles.resize(3);
    sub.Nbound = 3;
    sub.Mbound = 3.0;
    sub.ComovingMostBoundPosition = {10.0, 10.0, 10.0};
    for (int i = 0; i < 3; i++)
    {
      sub.Particles[i].Id = i;
      sub.Particles[i].Mass = 1.0;
      sub.Particles[i].ComovingPosition = {10.0, 10.0, 10.0};
    }
    sub.Particles[2].ComovingPosition = {11.0, 10.0, 10.0};
    sub.CalculateShape();
    for (int i = 0; i < 6; i++)
    {
      verify(std::isfinite(sub.InertialTensor[i]));
      verify(std::isfinite(sub.InertialTensorWeighted[i]));
    }
    verify(sub.InertialTensorWeighted[0] > 0.f);
  }

  // 3. Alive subhalo entering Unbind with 0 particles is marked dead
  {
    PointSnapshot_t snap({});
    snap.Cosmology.Set(1.0, 0.3, 0.7);
    snap.SetSnapshotIndex(7);
    Subhalo_t sub;
    sub.TrackId = 42;
    sub.SnapshotOfBirth = 0;
    sub.SnapshotOfDeath = SpecialConst::NullSnapshotId;
    sub.SpecificSelfPotentialEnergy = -10.f;
    sub.Unbind(snap);
    verify(!sub.IsAlive());
    verify(sub.SnapshotOfDeath == 7);
    verify(sub.Nbound == 0);
    verify(sub.SpecificSelfPotentialEnergy == 0.f);
  }

  // 4. Core dispersion under huge bulk velocity and PhaseSpaceDistance with zero dispersion
  {
    Subhalo_t sub;
    sub.Nbound = 4;
    sub.Particles.resize(4);
    for (int i = 0; i < 4; i++)
    {
      sub.Particles[i].Id = i;
      sub.Particles[i].Mass = 1.0;
#ifndef DM_ONLY
      sub.Particles[i].Type = TypeDM;
#endif
      sub.Particles[i].ComovingPosition = {10.0, 10.0, 10.0};
      sub.Particles[i].PhysicalVelocity = {1.0e5f, 1.0e5f, 1.0e5f};
    }
    sub.GetCorePhaseSpaceProperties();
    verify(std::isfinite(sub.CoreComovingSigmaR));
    verify(std::isfinite(sub.CorePhysicalSigmaV));
    verify(sub.CoreComovingSigmaR == 0.f);
    verify(sub.CorePhysicalSigmaV == 0.f);

    float d_same = sub.PhaseSpaceDistance(sub);
    verify(d_same == 0.f);

    Subhalo_t sub2 = sub;
    sub2.CoreComovingPosition = {11.0, 10.0, 10.0};
    float d_far = sub.PhaseSpaceDistance(sub2);
    verify(!std::isnan(d_far));
    verify(d_far > 2.f);
  }

  // 5. position_modulus always stays strictly below boxsize
  {
    HBTReal wrapped = position_modulus(static_cast<HBTReal>(-1e-6), static_cast<HBTReal>(100.0));
    verify(wrapped >= 0.0 && wrapped < 100.0);
  }

  // 6. GeoTree_t handles empty snapshot, rguess=0, coincident particles, and large-box precision
  {
    PointSnapshot_t empty_snap({});
    GeoTree_t empty_tree;
    empty_tree.Build(empty_snap);
    verify(empty_tree.NearestNeighbour({0.0, 0.0, 0.0}, 1.0) == -1);
    verify(empty_tree.NearestNeighbours({0.0, 0.0, 0.0}, 5, 1.0).empty());

    HBTConfig.BoxSize = 1000.0;
    HBTConfig.BoxHalf = 500.0;
    std::vector<HBTxyz> pts = {
      {900.0f, 900.0f, 900.0f},
      {900.0f, 900.0f, 900.0f},
      {900.0001f, 900.0f, 900.0f},
      {901.0f, 901.0f, 901.0f},
    };
    PointSnapshot_t snap(pts);
    GeoTree_t tree;
    tree.Build(snap);
    HBTInt ngb = tree.NearestNeighbour({900.0f, 900.0f, 900.0f}, 0.0f);
    verify(ngb == 0 || ngb == 1);
  }

  return 0;
}
