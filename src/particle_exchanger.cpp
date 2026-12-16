#include <type_traits>

#include "snapshot.h"
#include "particle_exchanger.h"

void create_Mpi_RemoteParticleType(MPI_Datatype &dtype)
{
  /* All ranks run the same binary on the same architecture, so register the
     whole trivially copyable struct as contiguous bytes rather than packing
     fields individually around padding. */
  static_assert(std::is_trivially_copyable<OrderedParticle_t>::value,
                "OrderedParticle_t must be trivially copyable for contiguous byte MPI transfer");
  static_assert(std::is_trivially_copyable<RemoteParticle_t>::value,
                "RemoteParticle_t must be trivially copyable for contiguous byte MPI transfer");
  MPI_Datatype raw_type;
  MPI_Type_contiguous(static_cast<int>(sizeof(RemoteParticle_t)), MPI_BYTE, &raw_type);
  MPI_Type_create_resized(raw_type, (MPI_Aint)0, static_cast<MPI_Aint>(sizeof(RemoteParticle_t)), &dtype);
  MPI_Type_free(&raw_type);
  MPI_Type_commit(&dtype);
}
