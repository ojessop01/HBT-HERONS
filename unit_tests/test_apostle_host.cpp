#include "io/apostle_io/apostle_io.h"
#include "verify.h"

int main()
{
  ParticleHost_t host;
  Particle_t &particle = host;
  particle.HostId = -1;
  host.HostId = 42;
  verify(particle.HostId == 42);
  return 0;
}
