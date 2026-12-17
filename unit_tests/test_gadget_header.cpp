#include "snapshot.h"
#include "io/gadget_io/gadget_io.h"
#include "verify.h"

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  GadgetHeader_t header{};
  if (rank == 0)
    for (int i = 0; i < TypeMax; ++i)
      header.npartTotal[i] = 100 + i;

  MPI_Datatype type;
  header.create_MPI_type(type);
  MPI_Bcast(&header, 1, type, 0, MPI_COMM_WORLD);
  MPI_Type_free(&type);
  for (int i = 0; i < TypeMax; ++i)
    verify(header.npartTotal[i] == 100u + i);
  MPI_Finalize();
  return 0;
}
