#include <iostream>
#include <assert.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <sstream>
#include <string>
#include <type_traits>
#include <typeinfo>

#include "mymath.h"
#include "snapshot.h"

std::ostream &operator<<(std::ostream &o, Particle_t &p)
{
  o << "[" << p.Id << ", " << p.Mass << ", " << p.ComovingPosition << ", " << p.PhysicalVelocity << "]";
  return o;
};

class ParticleKeyList_t : public KeyList_t<HBTInt, HBTInt>
{
  typedef HBTInt Index_t;
  typedef HBTInt Key_t;
  const ParticleSnapshot_t &Snap;

public:
  ParticleKeyList_t(ParticleSnapshot_t &snap) : Snap(snap){};
  Index_t size() const
  {
    return Snap.size();
  }
  Key_t GetKey(Index_t i) const
  {
    return Snap.GetId(i);
  }
  Index_t GetIndex(Index_t i) const
  {
    return i;
  }
};

void ParticleSnapshot_t::FillParticleHash()
{
  ParticleKeyList_t Ids(*this);
  ParticleHash->Fill(Ids);
  //   ParticleHash->GetKeyMinMax(IdMin, IdMax);
}
void ParticleSnapshot_t::ClearParticleHash()
{
  ParticleHash->Clear();
}

void ParticleSnapshot_t::AveragePosition(HBTxyz &CoM, const HBTInt Particles[], HBTInt NumPart) const
/*mass weighted average position*/
{
  HBTInt i, j;
  double sx[3], origin[3], msum;

  if (0 == NumPart)
    return;
  if (1 == NumPart)
  {
    copyHBTxyz(CoM, GetComovingPosition(Particles[0]));
    return;
  }

  sx[0] = sx[1] = sx[2] = 0.;
  msum = 0.;
  if (HBTConfig.PeriodicBoundaryOn)
    for (j = 0; j < 3; j++)
      origin[j] = GetComovingPosition(Particles[0])[j];

  for (i = 0; i < NumPart; i++)
  {
    HBTReal m = GetMass(Particles[i]);
    msum += m;
    for (j = 0; j < 3; j++)
      if (HBTConfig.PeriodicBoundaryOn)
        sx[j] += NEAREST(GetComovingPosition(Particles[i])[j] - origin[j]) * m;
      else
        sx[j] += GetComovingPosition(Particles[i])[j] * m;
  }

  for (j = 0; j < 3; j++)
  {
    sx[j] /= msum;
    if (HBTConfig.PeriodicBoundaryOn)
      sx[j] += origin[j];
    CoM[j] = sx[j];
  }
}
void ParticleSnapshot_t::AverageVelocity(HBTxyz &CoV, const HBTInt Particles[], HBTInt NumPart) const
/*mass weighted average velocity*/
{
  HBTInt i, j;
  double sv[3], msum;

  if (0 == NumPart)
    return;
  if (1 == NumPart)
  {
    copyHBTxyz(CoV, GetPhysicalVelocity(Particles[0]));
    return;
  }

  sv[0] = sv[1] = sv[2] = 0.;
  msum = 0.;

  for (i = 0; i < NumPart; i++)
  {
    HBTReal m = GetMass(Particles[i]);
    msum += m;
    for (j = 0; j < 3; j++)
      sv[j] += GetPhysicalVelocity(Particles[i])[j] * m;
  }

  for (j = 0; j < 3; j++)
    CoV[j] = sv[j] / msum;
}

void Particle_t::create_MPI_type(MPI_Datatype &dtype)
{
  /* All ranks run the same binary on the same architecture, so register the
     whole trivially copyable struct as contiguous bytes rather than packing
     fields individually around padding. */
  static_assert(std::is_trivially_copyable<Particle_t>::value,
                "Particle_t must be trivially copyable for contiguous byte MPI transfer");
  MPI_Datatype raw_type;
  MPI_Type_contiguous(static_cast<int>(sizeof(Particle_t)), MPI_BYTE, &raw_type);
  MPI_Type_create_resized(raw_type, (MPI_Aint)0, static_cast<MPI_Aint>(sizeof(Particle_t)), &dtype);
  MPI_Type_free(&raw_type);
  MPI_Type_commit(&dtype);
}

double AveragePosition(HBTxyz &CoM, const Particle_t Particles[], HBTInt NumPart)
/*mass weighted average position*/
{
  HBTInt i, j;
  double sx[3], origin[3], msum;

  if (0 == NumPart)
    return 0.;
  if (1 == NumPart)
  {
    copyHBTxyz(CoM, Particles[0].ComovingPosition);
    return Particles[0].Mass;
  }

  sx[0] = sx[1] = sx[2] = 0.;
  msum = 0.;
  if (HBTConfig.PeriodicBoundaryOn)
    for (j = 0; j < 3; j++)
      origin[j] = Particles[0].ComovingPosition[j];

  for (i = 0; i < NumPart; i++)
  {
    HBTReal m = Particles[i].Mass;
    msum += m;
    for (j = 0; j < 3; j++)
      if (HBTConfig.PeriodicBoundaryOn)
        sx[j] += NEAREST(Particles[i].ComovingPosition[j] - origin[j]) * m;
      else
        sx[j] += Particles[i].ComovingPosition[j] * m;
  }

  for (j = 0; j < 3; j++)
  {
    sx[j] /= msum;
    if (HBTConfig.PeriodicBoundaryOn)
      sx[j] += origin[j];
    CoM[j] = sx[j];
  }
  return msum;
}
double AverageVelocity(HBTxyz &CoV, const Particle_t Particles[], HBTInt NumPart)
/*mass weighted average velocity*/
{
  HBTInt i, j;
  double sv[3], msum;

  if (0 == NumPart)
    return 0.;
  if (1 == NumPart)
  {
    copyHBTxyz(CoV, Particles[0].GetPhysicalVelocity());
    return Particles[0].Mass;
  }

  sv[0] = sv[1] = sv[2] = 0.;
  msum = 0.;

  for (i = 0; i < NumPart; i++)
  {
    HBTReal m = Particles[i].Mass;
    msum += m;
    HBTxyz vel = Particles[i].GetPhysicalVelocity();
    for (j = 0; j < 3; j++)
      sv[j] += vel[j] * m;
  }

  for (j = 0; j < 3; j++)
    CoV[j] = sv[j] / msum;

  return msum;
}

void Snapshot_t::SphericalOverdensitySize(float &Mvir, float &Rvir, HBTReal VirialFactor,
                                          const std::vector<HBTReal> &RSorted, HBTReal ParticleMass) const
/*
 * find SphericalOverdensitySize from a given list of sorted particle distances.
 * all distances comoving.
 *
 * Brute-force method to scan from most-distant particle.
 *
 * currently only support constant particle mass.
 */
{
  HBTInt i, np = RSorted.size();
  HBTReal RhoVirial = VirialFactor * Cosmology.Hz * Cosmology.Hz / 2.0 / PhysicalConst::G / ParticleMass *
                      Cosmology.ScaleFactor * Cosmology.ScaleFactor * Cosmology.ScaleFactor;
  for (i = np; i > 0; i--)
  {
    HBTReal r = RSorted[i - 1];
    if (i > RhoVirial * r * r * r)
      break;
  }
  Mvir = i * ParticleMass;
  Rvir = pow(i / RhoVirial, 1.0 / 3); // comoving
}
void Snapshot_t::SphericalOverdensitySize(float &Mvir, float &Rvir, HBTReal VirialFactor,
                                          const std::vector<RadMassVel_t> &prof) const
/*
 * find SphericalOverdensitySize from a given list of sorted particle distances.
 * all distances comoving.
 *
 * Brute-force method to scan from most-distant particle.
 *
 */
{
  HBTReal RhoVirial = VirialFactor * Cosmology.Hz * Cosmology.Hz / 2.0 / PhysicalConst::G * Cosmology.ScaleFactor *
                      Cosmology.ScaleFactor * Cosmology.ScaleFactor;

  for (auto p = prof.rbegin(); p != prof.rend(); ++p)
  {
    auto r = p->r;
    auto m = p->m;
    if (m > RhoVirial * r * r * r)
    {
      Mvir = m;
      Rvir = pow(m / RhoVirial, 1.0 / 3); // comoving
      return;
    }
  }
}
void Snapshot_t::SphericalOverdensitySize2(float &Mvir, float &Rvir, HBTReal VirialFactor,
                                           const std::vector<HBTReal> &RSorted, HBTReal ParticleMass) const
/*
 * find SphericalOverdensitySize from a given list of sorted particle distances.
 * all distances comoving.
 *
 * Iterative method to guess the radius.
 *
 * currently only support constant particle mass.
 */
{
  HBTReal tol = 1e-5;
  HBTInt i, ndiv, np = RSorted.size();
  HBTReal rvir, rdiv;

  ndiv = np; // guess mass
  rdiv = RSorted[ndiv - 1];
  rvir = pow(2.0 * PhysicalConst::G * ndiv * ParticleMass / VirialFactor / Cosmology.Hz / Cosmology.Hz, 1.0 / 3) /
         Cosmology.ScaleFactor; // guess radius
  while (true)
  {
    if (rdiv > rvir) // reduce mass guess
    {
      for (i = ndiv - 1; i >= 0; i--)
      {
        if (RSorted[i] < rvir)
          break;
      }
      ndiv = i + 1;
    }
    else if (rdiv < rvir) // increase mass guess
    {
      for (i = ndiv; i < np; i++)
      {
        if (RSorted[i] >= rvir)
          break;
      }
      ndiv = i;
    }

    rdiv = rvir;
    rvir = pow(2.0 * PhysicalConst::G * ndiv * ParticleMass / VirialFactor / Cosmology.Hz / Cosmology.Hz, 1.0 / 3) /
           Cosmology.ScaleFactor; // recalibrate radius

    if (0 == ndiv || np == ndiv || fabs((rvir - rdiv) / rvir) < tol)
      break; // converged
  }

  Rvir = rvir;
  Mvir = ndiv * ParticleMass;
}

void ParticleSnapshot_t::ClearParticles()
/*this allows us to clear the particle data when it's no longer needed*/
{
#define RESET(x, T)                                                                                                    \
  {                                                                                                                    \
    std::vector<T>().swap(x);                                                                                               \
  }
  RESET(Particles, Particle_t);
#undef RESET
}

void ParticleSnapshot_t::Clear()
/*reset to empty*/
{
  ClearParticles();
  ClearParticleHash(); // even if you don't do this, the destructor will still clean up the memory.
  NumberOfParticlesOnAllNodes = 0;
}
