/* Small helpers shared by the HDF5 readers: RAII handles for HDF5 objects,
 * temporarily silencing the HDF5 error stack, checking whether a (possibly
 * nested) path exists, and raising an error on every MPI rank when any rank
 * failed, so that no rank is left waiting in a collective call. */

#ifndef IO_HELPERS_INCLUDED
#define IO_HELPERS_INCLUDED

#include <stdexcept>
#include <string>

#include "../hdf_wrapper.h"
#include "../mpi_wrapper.h"

namespace IOHelpers
{

/* Closes an HDF5 identifier when it goes out of scope. */
struct HdfGuard
{
  hid_t id;
  herr_t (*closer)(hid_t);
  HdfGuard(hid_t id_, herr_t (*closer_)(hid_t)) : id(id_), closer(closer_)
  {
  }
  ~HdfGuard()
  {
    if (id >= 0)
      closer(id);
  }
  HdfGuard(const HdfGuard &) = delete;
  HdfGuard &operator=(const HdfGuard &) = delete;
};

/* Disables automatic printing of the HDF5 error stack while in scope; errors
 * are reported through exceptions with a clear message instead. */
struct HdfSilenceErrors
{
  H5E_auto2_t old_func;
  void *old_client_data;
  HdfSilenceErrors() : old_func(nullptr), old_client_data(nullptr)
  {
    H5Eget_auto2(H5E_DEFAULT, &old_func, &old_client_data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  }
  ~HdfSilenceErrors()
  {
    H5Eset_auto2(H5E_DEFAULT, old_func, old_client_data);
  }
};

/* True if every component of a slash-separated path exists below loc. Unlike a
 * single H5Lexists call, this does not fail when an intermediate group is
 * missing. "/" and "" refer to loc itself. */
inline bool HdfPathExists(hid_t loc, const std::string &path)
{
  std::string partial;
  size_t start = 0;
  while (start <= path.size())
  {
    size_t end = path.find('/', start);
    if (end == std::string::npos)
      end = path.size();
    std::string component = path.substr(start, end - start);
    if (!component.empty())
    {
      partial += (partial.empty() ? "" : "/") + component;
      if (H5Lexists(loc, partial.c_str(), H5P_DEFAULT) <= 0)
        return false;
    }
    start = end + 1;
  }
  return true;
}

/* Collective error check: if any rank recorded a non-empty error string,
 * broadcast the message of the lowest failing rank and throw
 * std::runtime_error on all ranks. */
inline void ThrowIfAnyRankFailed(MpiWorker_t &world, const std::string &local_error)
{
  int has_err = local_error.empty() ? 0 : 1;
  int any_err = 0;
  MPI_Allreduce(&has_err, &any_err, 1, MPI_INT, MPI_MAX, world.Communicator);
  if (!any_err)
    return;

  int my_err_rank = local_error.empty() ? world.size() : world.rank();
  int first_err_rank = world.size();
  MPI_Allreduce(&my_err_rank, &first_err_rank, 1, MPI_INT, MPI_MIN, world.Communicator);

  std::string msg = local_error;
  world.SyncContainer(msg, MPI_CHAR, first_err_rank);
  throw std::runtime_error(msg);
}

} // namespace IOHelpers

#endif // IO_HELPERS_INCLUDED
