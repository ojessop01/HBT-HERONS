#include "membership_io.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

#include "../../config_parser.h"
#include "../../hash_integers.h"
#include "../../hdf_wrapper.h"
#include "../../mymath.h"
#include "../../pairwise_alltoallv.h"
#include "../comms/exchange_and_merge.h"
#include "../io_helpers.h"

namespace MembershipIO
{
namespace
{
using IOHelpers::HdfGuard;
using IOHelpers::HdfPathExists;
using IOHelpers::HdfSilenceErrors;
using IOHelpers::ThrowIfAnyRankFailed;

constexpr hsize_t CHUNK_ROWS = 1024 * 1024;
const std::string DEFAULT_NULL_ATTRIBUTE = "NullGroupID";

bool FileExists(const std::string &path)
{
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

std::string JoinPath(const std::string &dir, const std::string &name)
{
  if (!name.empty() && name[0] == '/')
    return name; // absolute
  if (dir.empty())
    return name;
  return dir + "/" + name;
}

/* One dataset pair (particle IDs, group IDs) in one file, and where its rows
 * sit in the concatenation of all pairs of all files for this snapshot. */
struct Segment_t
{
  int64_t file_index; // index into the list of file names
  int64_t pair_index; // index into GroupParticleIdDatasets / GroupIdDatasets
  int64_t num_rows;
  int64_t first_row; // global row number of the first row
  int64_t pid_u64;   // 1 if the particle ID dataset is unsigned 64-bit
  int64_t gid_u64;   // 1 if the group ID dataset is unsigned 64-bit
  int64_t null_id;   // value of the group ID meaning "no group" in this file
};
constexpr int SEGMENT_FIELDS = 7;

/* Checks that a dataset exists, is 1D and has an integer type. Returns its length. */
uint64_t InspectIntegerDataset1D(hid_t file, const std::string &dset_name, const std::string &filename,
                                 bool &is_unsigned_64)
{
  if (!HdfPathExists(file, dset_name))
    throw std::runtime_error("Missing required dataset '" + dset_name + "' in " + filename);

  HdfGuard dset(H5Dopen2(file, dset_name.c_str(), H5P_DEFAULT), H5Dclose);
  if (dset.id < 0)
    throw std::runtime_error("Failed to open dataset '" + dset_name + "' in " + filename);

  HdfGuard dtype(H5Dget_type(dset.id), H5Tclose);
  if (dtype.id < 0 || H5Tget_class(dtype.id) != H5T_INTEGER)
    throw std::runtime_error("Dataset '" + dset_name + "' in " + filename + " must have an integer datatype");
  is_unsigned_64 = (H5Tget_sign(dtype.id) == H5T_SGN_NONE && H5Tget_size(dtype.id) >= 8);

  HdfGuard space(H5Dget_space(dset.id), H5Sclose);
  if (space.id < 0)
    throw std::runtime_error("Failed to get dataspace of '" + dset_name + "' in " + filename);

  H5S_class_t sclass = H5Sget_simple_extent_type(space.id);
  if (sclass == H5S_NULL)
    return 0;
  if (sclass != H5S_SIMPLE)
    throw std::runtime_error("Dataset '" + dset_name + "' in " + filename + " must have a 1D dataspace");

  int ndims = H5Sget_simple_extent_ndims(space.id);
  if (ndims != 1)
    throw std::runtime_error("Dataset '" + dset_name + "' in " + filename + " must be 1D, got " +
                             std::to_string(ndims) + "D");

  hsize_t dims[1] = {0};
  H5Sget_simple_extent_dims(space.id, dims, nullptr);
  return static_cast<uint64_t>(dims[0]);
}

void ReadInt64Hyperslab(hid_t dset_id, const std::string &dset_name, const std::string &filename, bool is_unsigned_64,
                        hsize_t offset, hsize_t count, std::vector<int64_t> &out)
{
  out.resize(static_cast<size_t>(count));
  if (count == 0)
    return;

  HdfGuard fspace(H5Dget_space(dset_id), H5Sclose);
  if (fspace.id < 0)
    throw std::runtime_error("Failed to get dataspace for '" + dset_name + "' in " + filename);

  hsize_t start[1] = {offset};
  hsize_t cnt[1] = {count};
  if (H5Sselect_hyperslab(fspace.id, H5S_SELECT_SET, start, nullptr, cnt, nullptr) < 0)
    throw std::runtime_error("Hyperslab selection failed for '" + dset_name + "' in " + filename);

  HdfGuard mspace(H5Screate_simple(1, cnt, nullptr), H5Sclose);
  if (mspace.id < 0)
    throw std::runtime_error("Failed to create memory dataspace for '" + dset_name + "' in " + filename);

  if (is_unsigned_64)
  {
    std::vector<uint64_t> tmp(static_cast<size_t>(count));
    if (H5Dread(dset_id, H5T_NATIVE_UINT64, mspace.id, fspace.id, H5P_DEFAULT, tmp.data()) < 0)
      throw std::runtime_error("Failed reading '" + dset_name + "' from " + filename);
    for (size_t i = 0; i < tmp.size(); i++)
    {
      if (tmp[i] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("Unsigned 64-bit value in '" + dset_name + "' of " + filename + " overflows int64");
      out[i] = static_cast<int64_t>(tmp[i]);
    }
  }
  else
  {
    if (H5Dread(dset_id, H5T_NATIVE_INT64, mspace.id, fspace.id, H5P_DEFAULT, out.data()) < 0)
      throw std::runtime_error("Failed reading '" + dset_name + "' from " + filename);
  }
}

/* Reads the no-group value from an attribute. Returns false if the object or
 * attribute does not exist. */
bool ReadNullIdAttribute(hid_t file, const std::string &object, const std::string &name, const std::string &filename,
                         int64_t &value)
{
  if (object != "/" && !HdfPathExists(file, object))
    return false;
  htri_t exists = H5Aexists_by_name(file, object.c_str(), name.c_str(), H5P_DEFAULT);
  if (exists < 0)
    throw std::runtime_error("Failed checking attribute '" + object + "@" + name + "' in " + filename);
  if (exists == 0)
    return false;

  const std::string label = "'" + object + "@" + name + "' in " + filename;
  HdfGuard attr(H5Aopen_by_name(file, object.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  if (attr.id < 0)
    throw std::runtime_error("Failed to open attribute " + label);

  HdfGuard atype(H5Aget_type(attr.id), H5Tclose);
  if (atype.id < 0 || H5Tget_class(atype.id) != H5T_INTEGER)
    throw std::runtime_error("Attribute " + label + " must have an integer datatype");

  HdfGuard aspace(H5Aget_space(attr.id), H5Sclose);
  if (aspace.id < 0)
    throw std::runtime_error("Failed to get dataspace of attribute " + label);
  int andims = H5Sget_simple_extent_ndims(aspace.id);
  hsize_t adims[8] = {0};
  if (andims > 0 && andims <= 8)
    H5Sget_simple_extent_dims(aspace.id, adims, nullptr);
  if (!(andims == 0 || (andims == 1 && adims[0] == 1)))
    throw std::runtime_error("Attribute " + label + " must be a scalar or have length 1");

  if (H5Tget_sign(atype.id) == H5T_SGN_NONE && H5Tget_size(atype.id) >= 8)
  {
    uint64_t uval = 0;
    if (H5Aread(attr.id, H5T_NATIVE_UINT64, &uval) < 0)
      throw std::runtime_error("Failed to read attribute " + label);
    if (uval > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      throw std::runtime_error("Attribute " + label + " overflows int64");
    value = static_cast<int64_t>(uval);
  }
  else
  {
    if (H5Aread(attr.id, H5T_NATIVE_INT64, &value) < 0)
      throw std::runtime_error("Failed to read attribute " + label);
  }
  return true;
}

struct CatalogueRow_t
{
  HBTInt Id;
  HBTInt GroupId;
};
static_assert(sizeof(CatalogueRow_t) == 2 * sizeof(HBTInt), "CatalogueRow_t must be two contiguous HBTInts");

/* Root rank: finds the files of this snapshot, checks every dataset pair and
 * reads the no-group value of each file. */
void InspectFiles(int snapshot_id, const std::string &snapshot_name, std::vector<std::string> &file_names,
                  std::vector<Segment_t> &segments, std::string &null_source)
{
  bool uses_file = false;
  std::string first = JoinPath(HBTConfig.HaloPath, ExpandFileNamePattern(HBTConfig.GroupFileNamePattern, snapshot_id,
                                                                         snapshot_name, 0, uses_file));
  if (!uses_file)
  {
    file_names.push_back(first);
  }
  else
  {
    for (int ifile = 0;; ifile++)
    {
      std::string name = JoinPath(HBTConfig.HaloPath, ExpandFileNamePattern(HBTConfig.GroupFileNamePattern, snapshot_id,
                                                                            snapshot_name, ifile, uses_file));
      if (!FileExists(name))
        break;
      file_names.push_back(name);
    }
  }
  if (file_names.empty() || !FileExists(file_names[0]))
    throw std::runtime_error("Failed to open FoF membership file " + first + " (GroupFileNamePattern " +
                             HBTConfig.GroupFileNamePattern + ")");

  const bool attr_disabled = (HBTConfig.GroupNullIdAttribute == "none" || HBTConfig.GroupNullIdAttribute.empty());
  const bool attr_required = !attr_disabled && HBTConfig.GroupNullIdAttribute != DEFAULT_NULL_ATTRIBUTE;
  std::string attr_object, attr_name;
  if (!attr_disabled)
    ParseAttributeSpec(HBTConfig.GroupNullIdAttribute, attr_object, attr_name);

  int64_t first_row = 0;
  int num_from_attr = 0;
  for (size_t ifile = 0; ifile < file_names.size(); ifile++)
  {
    const std::string &fname = file_names[ifile];
    HdfGuard file(H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (file.id < 0)
      throw std::runtime_error("Failed to open FoF membership file " + fname);

    int64_t null_id = static_cast<int64_t>(HBTConfig.GroupNullId);
    if (!attr_disabled)
    {
      if (ReadNullIdAttribute(file.id, attr_object, attr_name, fname, null_id))
        num_from_attr++;
      else if (attr_required)
        throw std::runtime_error("Attribute '" + HBTConfig.GroupNullIdAttribute +
                                 "' (GroupNullIdAttribute) not found in " + fname);
    }

    for (size_t ipair = 0; ipair < HBTConfig.GroupParticleIdDatasets.size(); ipair++)
    {
      const std::string &pid_name = HBTConfig.GroupParticleIdDatasets[ipair];
      const std::string &gid_name = HBTConfig.GroupIdDatasets[ipair];
      bool pid_u64 = false, gid_u64 = false;
      uint64_t n_pid = InspectIntegerDataset1D(file.id, pid_name, fname, pid_u64);
      uint64_t n_gid = InspectIntegerDataset1D(file.id, gid_name, fname, gid_u64);
      if (n_pid != n_gid)
        throw std::runtime_error("Dataset length mismatch in " + fname + ": '" + pid_name + "' has " +
                                 std::to_string(n_pid) + " elements, '" + gid_name + "' has " + std::to_string(n_gid));
      segments.push_back(Segment_t{static_cast<int64_t>(ifile), static_cast<int64_t>(ipair),
                                   static_cast<int64_t>(n_pid), first_row, pid_u64 ? 1 : 0, gid_u64 ? 1 : 0, null_id});
      first_row += static_cast<int64_t>(n_pid);
    }
  }

  std::ostringstream oss;
  if (num_from_attr == static_cast<int>(file_names.size()))
    oss << "attribute " << HBTConfig.GroupNullIdAttribute;
  else if (num_from_attr == 0)
    oss << "GroupNullId " << HBTConfig.GroupNullId;
  else
    oss << "attribute " << HBTConfig.GroupNullIdAttribute << " in " << num_from_attr << " of " << file_names.size()
        << " files, GroupNullId " << HBTConfig.GroupNullId << " in the others";
  null_source = oss.str();
}

} // namespace

bool IsMembershipGroup(const std::string &GroupFileFormat)
{
  return GroupFileFormat == "membership_hdf5";
}

std::string ExpandFileNamePattern(const std::string &pattern, int snapshot_id, const std::string &snapshot_name,
                                  int file_index, bool &uses_file)
{
  uses_file = false;
  std::string out;
  size_t i = 0;
  while (i < pattern.size())
  {
    char c = pattern[i];
    if (c == '}')
      throw std::invalid_argument("Unmatched '}' in file name pattern '" + pattern + "'");
    if (c != '{')
    {
      out += c;
      i++;
      continue;
    }
    size_t close = pattern.find('}', i);
    if (close == std::string::npos)
      throw std::invalid_argument("Unmatched '{' in file name pattern '" + pattern + "'");
    std::string token = pattern.substr(i + 1, close - i - 1);
    std::string key = token, width_str;
    size_t colon = token.find(':');
    if (colon != std::string::npos)
    {
      key = token.substr(0, colon);
      width_str = token.substr(colon + 1);
    }
    int width = 0;
    if (!width_str.empty())
    {
      if (width_str.size() > 2 || !std::all_of(width_str.begin(), width_str.end(), ::isdigit))
        throw std::invalid_argument("Invalid width in '{" + token + "}' of file name pattern '" + pattern + "'");
      width = std::stoi(width_str);
    }

    auto padded = [width](long long v) {
      std::string s = std::to_string(v < 0 ? -v : v);
      if (static_cast<int>(s.size()) < width)
        s = std::string(width - s.size(), '0') + s;
      return (v < 0 ? "-" : "") + s;
    };

    if (key == "snapshot")
      out += padded(snapshot_id);
    else if (key == "file")
    {
      uses_file = true;
      if (file_index < 0)
        throw std::invalid_argument("File name pattern '" + pattern + "' contains {file}, which is not allowed here");
      out += padded(file_index);
    }
    else if (key == "name" && width_str.empty() && colon == std::string::npos)
    {
      if (snapshot_name.empty())
        throw std::invalid_argument("File name pattern '" + pattern +
                                    "' uses {name}, but no snapshotlist.txt was found in SubhaloPath");
      out += snapshot_name;
    }
    else
      throw std::invalid_argument("Unknown placeholder '{" + token + "}' in file name pattern '" + pattern +
                                  "' (allowed: {snapshot}, {snapshot:N}, {file}, {file:N}, {name})");
    i = close + 1;
  }
  return out;
}

void ParseAttributeSpec(const std::string &spec, std::string &object, std::string &name)
{
  size_t at = spec.rfind('@');
  if (at == std::string::npos)
  {
    object = "/";
    name = spec;
  }
  else
  {
    object = spec.substr(0, at);
    name = spec.substr(at + 1);
    if (object.empty())
      object = "/";
  }
  if (name.empty())
    throw std::invalid_argument("Attribute specification '" + spec + "' has no attribute name after '@'");
}

void MembershipReader_t::LoadGroups(MpiWorker_t &world, const ParticleSnapshot_t &partsnap, std::vector<Halo_t> &Halos)
{
  Halos.clear();

  const int root = 0;
  const int snapshot_id = partsnap.GetSnapshotId();
  const int snapshot_index = partsnap.GetSnapshotIndex();

  std::vector<std::string> file_names;
  std::vector<Segment_t> segments;
  std::string root_error;

  if (world.rank() == root)
  {
    HdfSilenceErrors silence_hdf5;
    try
    {
      std::string snapshot_name;
      if (!HBTConfig.SnapshotNameList.empty() && snapshot_index >= 0 &&
          snapshot_index < static_cast<int>(HBTConfig.SnapshotNameList.size()))
        snapshot_name = HBTConfig.SnapshotNameList[snapshot_index];

      std::string null_source;
      InspectFiles(snapshot_id, snapshot_name, file_names, segments, null_source);

      int64_t total = segments.empty() ? 0 : segments.back().first_row + segments.back().num_rows;
      std::cout << "Reading FoF memberships for snapshot " << snapshot_id << ": " << total << " rows in "
                << file_names.size() << " file(s), " << HBTConfig.GroupParticleIdDatasets.size()
                << " dataset pair(s) per file; no-group value from " << null_source << std::endl;
    }
    catch (const std::exception &e)
    {
      root_error = e.what();
    }
  }
  ThrowIfAnyRankFailed(world, root_error);

  /* Share the file list and segment table with every rank. */
  world.SyncVectorString(file_names, root);
  {
    std::vector<int64_t> packed;
    if (world.rank() == root)
    {
      packed.reserve(segments.size() * SEGMENT_FIELDS);
      for (const auto &s : segments)
        packed.insert(packed.end(),
                      {s.file_index, s.pair_index, s.num_rows, s.first_row, s.pid_u64, s.gid_u64, s.null_id});
    }
    world.SyncContainer(packed, MPI_INT64_T, root);
    if (world.rank() != root)
    {
      segments.resize(packed.size() / SEGMENT_FIELDS);
      for (size_t i = 0; i < segments.size(); i++)
      {
        const int64_t *p = &packed[i * SEGMENT_FIELDS];
        segments[i] = Segment_t{p[0], p[1], p[2], p[3], p[4], p[5], p[6]};
      }
    }
  }
  const uint64_t total_rows =
    segments.empty() ? 0 : static_cast<uint64_t>(segments.back().first_row + segments.back().num_rows);

  /* Particles not listed in any group keep this HostId, which
   * SubhaloSnapshot_t::ConstrainToSingleHost recognises as hostless. Reset it
   * on every snapshot particle so memberships are always up to date. */
  const HBTInt hostless_id = HBTConfig.ParticleNullGroupId;
  auto &snap_particles = const_cast<std::vector<Particle_t> &>(partsnap.Particles);
  for (size_t i = 0; i < snap_particles.size(); i++)
    snap_particles[i].HostId = hostless_id;

  if (total_rows == 0)
  {
    global_timer.Tick("halo_io", world.Communicator);
    global_timer.Tick("halo_comms", world.Communicator);
    HBTConfig.GroupLoadedFullParticle = true;
    return;
  }

  /* This rank reads global rows [row_start, row_start + row_count), which may
   * span several dataset pairs and files. */
  const uint64_t nprocs = static_cast<uint64_t>(world.size());
  const uint64_t urank = static_cast<uint64_t>(world.rank());
  const uint64_t base_rows = total_rows / nprocs;
  const uint64_t rem_rows = total_rows % nprocs;
  const uint64_t row_count = base_rows + (urank < rem_rows ? 1 : 0);
  const uint64_t row_start = urank * base_rows + std::min(urank, rem_rows);
  const uint64_t row_end = row_start + row_count;

  std::vector<CatalogueRow_t> local_rows;
  local_rows.reserve(static_cast<size_t>(row_count));

  const int max_io = (HBTConfig.MaxConcurrentIO > 0) ? HBTConfig.MaxConcurrentIO : world.size();
  for (int batch_start = 0; batch_start < world.size(); batch_start += max_io)
  {
    std::string local_error;
    if (world.rank() >= batch_start && world.rank() < batch_start + max_io && row_count > 0)
    {
      HdfSilenceErrors silence_hdf5;
      try
      {
        int64_t open_file = -1;
        hid_t file_id = -1;
        auto close_file = [&]() {
          if (file_id >= 0)
            H5Fclose(file_id);
          file_id = -1;
        };

        std::vector<int64_t> pid_buf, gid_buf;
        for (const auto &seg : segments)
        {
          const uint64_t seg_begin = static_cast<uint64_t>(seg.first_row);
          const uint64_t seg_end = seg_begin + static_cast<uint64_t>(seg.num_rows);
          const uint64_t lo = std::max(seg_begin, row_start);
          const uint64_t hi = std::min(seg_end, row_end);
          if (lo >= hi)
            continue;

          const std::string &fname = file_names[seg.file_index];
          if (open_file != seg.file_index)
          {
            close_file();
            file_id = H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if (file_id < 0)
              throw std::runtime_error("Failed to open FoF membership file " + fname);
            open_file = seg.file_index;
          }
          const std::string &pid_name = HBTConfig.GroupParticleIdDatasets[seg.pair_index];
          const std::string &gid_name = HBTConfig.GroupIdDatasets[seg.pair_index];
          HdfGuard dset_pid(H5Dopen2(file_id, pid_name.c_str(), H5P_DEFAULT), H5Dclose);
          HdfGuard dset_gid(H5Dopen2(file_id, gid_name.c_str(), H5P_DEFAULT), H5Dclose);
          if (dset_pid.id < 0 || dset_gid.id < 0)
            throw std::runtime_error("Failed to open datasets '" + pid_name + "' and '" + gid_name + "' in " + fname);

          for (uint64_t done = lo; done < hi;)
          {
            hsize_t chunk = std::min<hsize_t>(CHUNK_ROWS, static_cast<hsize_t>(hi - done));
            hsize_t offset = static_cast<hsize_t>(done - seg_begin);
            ReadInt64Hyperslab(dset_pid.id, pid_name, fname, seg.pid_u64 != 0, offset, chunk, pid_buf);
            ReadInt64Hyperslab(dset_gid.id, gid_name, fname, seg.gid_u64 != 0, offset, chunk, gid_buf);

            for (size_t i = 0; i < static_cast<size_t>(chunk); i++)
            {
              int64_t pid = pid_buf[i];
              int64_t gid = gid_buf[i];
              if (pid < 0)
                throw std::runtime_error("Negative particle ID " + std::to_string(pid) + " in '" + pid_name + "' of " +
                                         fname);
              if (pid > static_cast<int64_t>(std::numeric_limits<HBTInt>::max()))
                throw std::runtime_error("Particle ID " + std::to_string(pid) + " in " + fname +
                                         " overflows HBTInt; rebuild with -DHBT_INT8=ON");

              HBTInt internal_gid = SpecialConst::NullHaloId;
              if (gid != seg.null_id)
              {
                if (gid < 0)
                  throw std::runtime_error("Negative group ID " + std::to_string(gid) + " in '" + gid_name + "' of " +
                                           fname + " (group IDs must be >= 0; the no-group value here is " +
                                           std::to_string(seg.null_id) + ")");
                if (gid > static_cast<int64_t>(std::numeric_limits<HBTInt>::max()))
                  throw std::runtime_error("Group ID " + std::to_string(gid) + " in " + fname +
                                           " overflows HBTInt; rebuild with -DHBT_INT8=ON");
                if (static_cast<HBTInt>(gid) == hostless_id)
                  throw std::runtime_error("Group ID " + std::to_string(gid) + " in " + fname +
                                           " equals ParticleNullGroupId (" + std::to_string(hostless_id) + ")");
                internal_gid = static_cast<HBTInt>(gid);
              }
              local_rows.push_back(CatalogueRow_t{static_cast<HBTInt>(pid), internal_gid});
            }
            done += static_cast<uint64_t>(chunk);
          }
        }
        close_file();
      }
      catch (const std::exception &e)
      {
        local_error = e.what();
      }
    }
    ThrowIfAnyRankFailed(world, local_error);
  }

  global_timer.Tick("halo_io", world.Communicator);

  /* Send every (particle ID, group ID) row to the rank that holds that particle
   * (particles are distributed by the hash of their ID). All copies of an ID
   * then meet on one rank, so duplicates are found, and the result does not
   * depend on the row order in the files. */
  const int comm_size = world.size();
  std::vector<int64_t> send_counts(comm_size, 0);
  for (size_t i = 0; i < local_rows.size(); i++)
    send_counts[RankFromIdHash(local_rows[i].Id, comm_size)]++;

  std::vector<int64_t> send_displs(comm_size, 0);
  for (int r = 1; r < comm_size; r++)
    send_displs[r] = send_displs[r - 1] + send_counts[r - 1];

  {
    std::vector<CatalogueRow_t> sorted_send(local_rows.size());
    std::vector<int64_t> cursor = send_displs;
    for (size_t i = 0; i < local_rows.size(); i++)
    {
      int dest = RankFromIdHash(local_rows[i].Id, comm_size);
      sorted_send[static_cast<size_t>(cursor[dest]++)] = local_rows[i];
    }
    local_rows.swap(sorted_send);
  }

  std::vector<int64_t> recv_counts(comm_size, 0);
  std::vector<int64_t> recv_displs(comm_size, 0);
  ExchangeCounts(send_counts, send_displs, recv_counts, recv_displs, world.Communicator);

  int64_t total_recv = 0;
  for (int r = 0; r < comm_size; r++)
    total_recv += recv_counts[r];
  std::vector<CatalogueRow_t> recv_rows(static_cast<size_t>(total_recv));

  MPI_Datatype mpi_row_type;
  MPI_Type_contiguous(2, MPI_HBT_INT, &mpi_row_type);
  MPI_Type_commit(&mpi_row_type);

  CatalogueRow_t dummy_send{0, 0}, dummy_recv{0, 0};
  const void *send_ptr = local_rows.empty() ? static_cast<const void *>(&dummy_send) : local_rows.data();
  void *recv_ptr = recv_rows.empty() ? static_cast<void *>(&dummy_recv) : recv_rows.data();
  Pairwise_Alltoallv(send_ptr, send_counts.data(), send_displs.data(), mpi_row_type, recv_ptr, recv_counts.data(),
                     recv_displs.data(), mpi_row_type, world.Communicator);

  MPI_Type_free(&mpi_row_type);
  VectorFree(local_rows);

  /* Check for duplicate and unknown IDs, set HostId of grouped particles and
   * collect the members of every group held on this rank. */
  struct MatchedMember_t
  {
    HBTInt GroupId;
    HBTInt SnapIndex;
    HBTInt ParticleId;
  };
  std::vector<MatchedMember_t> members;

  std::string match_error;
  try
  {
    std::sort(recv_rows.begin(), recv_rows.end(),
              [](const CatalogueRow_t &a, const CatalogueRow_t &b) { return a.Id < b.Id; });

    for (size_t i = 1; i < recv_rows.size(); i++)
      if (recv_rows[i].Id == recv_rows[i - 1].Id)
        throw std::runtime_error("Duplicate particle ID " + std::to_string(recv_rows[i].Id) +
                                 " in the FoF membership files of snapshot " + std::to_string(snapshot_id) + " (" +
                                 file_names[0] + (file_names.size() > 1 ? ", ..." : "") + ")");

    members.reserve(recv_rows.size());
    for (size_t i = 0; i < recv_rows.size(); i++)
    {
      HBTInt pid = recv_rows[i].Id;
      HBTInt snap_idx = partsnap.GetIndex(pid);
      if (snap_idx == SpecialConst::NullParticleId || snap_idx < 0)
        throw std::runtime_error("Particle ID " + std::to_string(pid) + " in the FoF membership files of snapshot " +
                                 std::to_string(snapshot_id) + " (" + file_names[0] +
                                 (file_names.size() > 1 ? ", ..." : "") +
                                 ") is not among the particles loaded from the snapshot");

      HBTInt gid = recv_rows[i].GroupId;
      if (gid != SpecialConst::NullHaloId)
      {
        snap_particles[snap_idx].HostId = gid;
        members.push_back(MatchedMember_t{gid, snap_idx, pid});
      }
    }
  }
  catch (const std::exception &e)
  {
    match_error = e.what();
  }
  VectorFree(recv_rows);
  ThrowIfAnyRankFailed(world, match_error);

  /* Build the local fragments of each group, sorted by (group ID, particle ID)
   * so their contents do not depend on the row order in the files. */
  std::sort(members.begin(), members.end(), [](const MatchedMember_t &a, const MatchedMember_t &b) {
    if (a.GroupId != b.GroupId)
      return a.GroupId < b.GroupId;
    return a.ParticleId < b.ParticleId;
  });

  if (!members.empty())
  {
    std::vector<std::pair<HBTInt, size_t>> group_counts;
    for (size_t i = 0; i < members.size(); i++)
    {
      if (group_counts.empty() || group_counts.back().first != members[i].GroupId)
        group_counts.emplace_back(members[i].GroupId, 1);
      else
        group_counts.back().second++;
    }

    Halos.resize(group_counts.size());
    size_t cursor = 0;
    for (size_t h = 0; h < group_counts.size(); h++)
    {
      Halos[h].HaloId = group_counts[h].first;
      size_t np = group_counts[h].second;
      Halos[h].Particles.resize(np);
      for (size_t j = 0; j < np; j++)
        Halos[h].Particles[j] = snap_particles[members[cursor++].SnapIndex];
    }
  }
  VectorFree(members);

  /* Merge fragments of the same group held on different ranks. */
  int64_t local_num_fragments = static_cast<int64_t>(Halos.size());
  int64_t global_num_fragments = 0;
  MPI_Allreduce(&local_num_fragments, &global_num_fragments, 1, MPI_INT64_T, MPI_SUM, world.Communicator);
  if (global_num_fragments > 0)
    CollectHaloFragments(world, Halos);

  global_timer.Tick("halo_comms", world.Communicator);
  HBTConfig.GroupLoadedFullParticle = true;
}

} // namespace MembershipIO
