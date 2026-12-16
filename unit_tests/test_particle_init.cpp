#include "io/apostle_io/apostle_io.h"
#include "snapshot.h"
#include "verify.h"

int main(int argc, char *argv[])
{
  // Particle_t constructors must initialize HostId, Type, and InternalEnergy
  {
    Particle_t p;
    verify(p.Id == SpecialConst::NullParticleId);
    verify(p.HostId == SpecialConst::NullHaloId);
    verify(p.Mass == 0.f);
#ifndef DM_ONLY
    verify(p.Type == TypeDM);
#ifdef HAS_THERMAL_ENERGY
    verify(p.InternalEnergy == 0.);
#endif
#endif

    Particle_t p2(12345);
    verify(p2.Id == 12345);
    verify(p2.HostId == SpecialConst::NullHaloId);
#ifndef DM_ONLY
    verify(p2.Type == TypeDM);
#ifdef HAS_THERMAL_ENERGY
    verify(p2.InternalEnergy == 0.);
#endif
#endif
  }

  // ParticleHost_t must not shadow Particle_t::HostId when sliced to Particle_t
  {
    ParticleHost_t ph;
    ph.Id = 99;
    ph.HostId = 42;
    Particle_t base = ph;
    verify(base.Id == 99);
    verify(base.HostId == 42);
  }

  return 0;
}
