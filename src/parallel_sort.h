#ifndef PARALLEL_SORT_H_INCLUDED
#define PARALLEL_SORT_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

/* OpenMP merge sort.
 *
 * The range is cut into one block per thread and each block is sorted with
 * std::sort at the same time. Sorted runs are then merged in pairs, doubling
 * the run length each round, until one run is left. Every pairwise merge is
 * cut into pieces of equal output length using the merge path: for an output
 * position d, a binary search finds how many of the first d outputs come from
 * each of the two runs. So all threads take part in every round, including
 * the last one, which merges two halves of the whole range.
 *
 * Needs a buffer as large as the range. Like std::sort it is not stable: the
 * order of equal elements depends on the number of threads. It runs serially
 * inside an active parallel region, without OpenMP, or for small ranges. */
namespace ParallelSortDetail
{
/* Number of elements of [a, a + na) among the first d outputs of merging it
 * with [b, b + nb), where equal elements from a come first. */
template <class T, class Compare>
std::size_t MergePathSplit(const T *a, std::size_t na, const T *b, std::size_t nb, std::size_t d, Compare comp)
{
  std::size_t lo = d > nb ? d - nb : 0;
  std::size_t hi = d < na ? d : na;
  while (lo < hi)
  {
    std::size_t mid = lo + (hi - lo) / 2;
    /* Take a[mid] before b[d - mid - 1] unless b's element is strictly smaller. */
    if (comp(b[d - mid - 1], a[mid]))
      hi = mid;
    else
      lo = mid + 1;
  }
  return lo;
}

struct MergePiece_t
{
  std::size_t a_begin, a_end; // run A, as offsets into the range
  std::size_t b_begin, b_end; // run B (empty for an unpaired run that is only copied)
  std::size_t d_begin, d_end; // output positions within this merge, counted from a_begin
};
} // namespace ParallelSortDetail

template <class RandomIt, class Compare>
void ParallelSort(RandomIt first, RandomIt last, Compare comp)
{
  using T = typename std::iterator_traits<RandomIt>::value_type;
  using namespace ParallelSortDetail;
  const std::size_t n = last - first;

  int nthreads = 1;
#ifdef _OPENMP
  if (!omp_in_parallel())
    nthreads = omp_get_max_threads();
#endif
  const std::size_t MinParallelSize = 100000;
  if (nthreads < 2 || n < MinParallelSize)
  {
    std::sort(first, last, comp);
    return;
  }

  /* Sort one block per thread. */
  const int nruns = nthreads;
  std::vector<std::size_t> run_start(nruns + 1);
  for (int i = 0; i <= nruns; i++)
    run_start[i] = n * i / nruns;
#pragma omp parallel for schedule(static, 1) num_threads(nthreads)
  for (int i = 0; i < nruns; i++)
    std::sort(first + run_start[i], first + run_start[i + 1], comp);

  /* Merge runs in pairs until one is left, alternating between the range and
   * the buffer. new T[] leaves trivially constructible members uninitialised,
   * so the buffer costs no extra pass over memory. */
  std::unique_ptr<T[]> buffer(new T[n]);
  T *src = &*first, *dst = buffer.get();
  const std::size_t piece_size = std::max<std::size_t>(n / (4 * (std::size_t)nthreads), 1);

  while (run_start.size() > 2)
  {
    /* Pieces of roughly equal output length for this round. */
    std::vector<MergePiece_t> pieces;
    std::vector<std::size_t> next_start;
    for (std::size_t r = 0; r + 1 < run_start.size(); r += 2)
    {
      const std::size_t a0 = run_start[r], a1 = run_start[r + 1];
      const std::size_t b1 = (r + 2 < run_start.size()) ? run_start[r + 2] : a1;
      const std::size_t len = b1 - a0;
      next_start.push_back(a0);
      for (std::size_t d = 0; d < len; d += piece_size)
        pieces.push_back({a0, a1, a1, b1, d, std::min(d + piece_size, len)});
    }
    next_start.push_back(n);

#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (std::size_t p = 0; p < pieces.size(); p++)
    {
      const MergePiece_t &m = pieces[p];
      const T *a = src + m.a_begin, *b = src + m.b_begin;
      const std::size_t na = m.a_end - m.a_begin, nb = m.b_end - m.b_begin;
      const std::size_t i0 = MergePathSplit(a, na, b, nb, m.d_begin, comp);
      const std::size_t i1 = MergePathSplit(a, na, b, nb, m.d_end, comp);
      std::merge(a + i0, a + i1, b + (m.d_begin - i0), b + (m.d_end - i1), dst + m.a_begin + m.d_begin, comp);
    }

    std::swap(src, dst);
    run_start.swap(next_start);
  }

  /* An odd number of rounds leaves the result in the buffer. */
  if (src != &*first)
  {
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (std::size_t i = 0; i < n; i++)
      first[i] = src[i];
  }
}

#endif
