#include <limits>
#include <mpi.h>
#include <string>
#include <vector>

#include "datatypes.h"
#include "hash_integers.h"
#include "mpi_wrapper.h"
#include "mymath.h"
#include "pairwise_alltoallv.h"
#include "verify.h"

static void test_closest_factors()
{
  // Perfect cubes should factor into {k, k, k} (regression for pow(64, 1./3.) < 4)
  for (int k = 1; k <= 20; k++)
  {
    auto f = ClosestFactors(k * k * k, 3);
    verify(f.size() == 3);
    verify(f[0] == k && f[1] == k && f[2] == k);
  }

  // Perfect squares in 2D
  for (int k = 1; k <= 30; k++)
  {
    auto f = ClosestFactors(k * k, 2);
    verify(f.size() == 2);
    verify(f[0] == k && f[1] == k);
  }

  // Product invariant for 1..500
  for (int n = 1; n <= 500; n++)
  {
    auto f = ClosestFactors(n, 3);
    verify(f.size() == 3);
    verify(f[0] >= 1 && f[1] >= 1 && f[2] >= 1);
    verify(f[0] * f[1] * f[2] == n);
  }
}

static void test_rank_from_id_hash()
{
  const std::vector<HBTInt> edge_ids = {
    0,
    1,
    -1,
    1002417892, // hashes to INT_MIN when HBT_INT8=OFF
    std::numeric_limits<HBTInt>::min(),
    std::numeric_limits<HBTInt>::max(),
  };

  for (int comm_size : {1, 2, 3, 4, 7, 16, 128})
  {
    for (HBTInt id : edge_ids)
    {
      int r = RankFromIdHash(id, comm_size);
      verify(r >= 0 && r < comm_size);
    }
  }
}

static void test_mpi_helpers(MpiWorker_t &world)
{
  // RankAdd with negative and large offsets
  for (int diff = -3 * world.size(); diff <= 3 * world.size(); diff++)
  {
    int target = world.RankAdd(diff);
    verify(target >= 0 && target < world.size());
    int expected = ((world.rank() + diff) % world.size() + world.size()) % world.size();
    verify(target == expected);
  }

  // SyncVectorString round-trip
  std::vector<std::string> strs;
  if (world.rank() == 0)
    strs = {"alpha", "beta_gamma", "123"};
  world.SyncVectorString(strs, 0);
  verify(strs.size() == 3);
  verify(strs[0] == "alpha" && strs[1] == "beta_gamma" && strs[2] == "123");

  // Pairwise_Alltoallv with max_send_size smaller than sizeof(HBTInt) should not loop forever
  std::vector<HBTInt> sendcounts(world.size(), 2), senddispls(world.size()), recvcounts(world.size(), 2),
    recvdispls(world.size());
  std::vector<HBTInt> sendbuf(2 * world.size()), recvbuf(2 * world.size(), -1);
  for (int r = 0; r < world.size(); r++)
  {
    senddispls[r] = 2 * r;
    recvdispls[r] = 2 * r;
    sendbuf[2 * r] = world.rank() * 100 + r;
    sendbuf[2 * r + 1] = world.rank() * 100 + r + 50;
  }
  Pairwise_Alltoallv(sendbuf, sendcounts, senddispls, MPI_HBT_INT, recvbuf, recvcounts, recvdispls, MPI_HBT_INT,
                     world.Communicator, 1);
  for (int r = 0; r < world.size(); r++)
  {
    verify(recvbuf[2 * r] == r * 100 + world.rank());
    verify(recvbuf[2 * r + 1] == r * 100 + world.rank() + 50);
  }
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  {
    MpiWorker_t world(MPI_COMM_WORLD);
    if (world.rank() == 0)
    {
      test_closest_factors();
      test_rank_from_id_hash();
    }
    test_mpi_helpers(world);
  }
  MPI_Finalize();
  return 0;
}
