#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

#include "parallel_sort.h"
#include "verify.h"

/* ParallelSort must give the same result as std::sort for unique keys, and a
 * sorted permutation of the input when there are ties, for any size and
 * thread count (including sizes that are not a multiple of the number of
 * threads and an odd number of runs). */
struct Item_t
{
  long long key;
  long long payload;
};

int main(int argc, char *argv[])
{
  std::mt19937_64 rng(12345);
  auto by_key = [](const Item_t &a, const Item_t &b) { return a.key < b.key; };

  for (std::size_t n : {0UL, 1UL, 17UL, 99999UL, 100000UL, 250001UL, 1000003UL})
  {
    for (int nthreads : {1, 2, 3, 4, 7})
    {
#ifdef _OPENMP
      omp_set_num_threads(nthreads);
#endif
      /* Unique keys: identical to std::sort. */
      std::vector<Item_t> items(n);
      std::vector<long long> keys(n);
      std::iota(keys.begin(), keys.end(), -(long long)n / 2);
      std::shuffle(keys.begin(), keys.end(), rng);
      for (std::size_t i = 0; i < n; i++)
        items[i] = {keys[i], (long long)i};
      std::vector<Item_t> expected = items;
      std::sort(expected.begin(), expected.end(), by_key);
      ParallelSort(items.begin(), items.end(), by_key);
      for (std::size_t i = 0; i < n; i++)
      {
        verify(items[i].key == expected[i].key);
        verify(items[i].payload == expected[i].payload);
      }

      /* Many ties: sorted, and still a permutation of the input. */
      long long payload_sum = 0;
      for (std::size_t i = 0; i < n; i++)
      {
        items[i] = {(long long)(rng() % 50), (long long)i};
        payload_sum += i;
      }
      ParallelSort(items.begin(), items.end(), by_key);
      verify(std::is_sorted(items.begin(), items.end(), by_key));
      std::vector<char> seen(n, 0);
      for (auto &item : items)
      {
        verify(item.payload >= 0 && item.payload < (long long)n);
        verify(!seen[item.payload]);
        seen[item.payload] = 1;
      }
    }
  }
  return 0;
}
