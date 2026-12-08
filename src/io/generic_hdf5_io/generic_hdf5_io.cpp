#include "generic_hdf5_io.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

#include "../../config_parser.h"
#include "../../hdf_wrapper.h"
#include "../../mymath.h"
#include "../io_helpers.h"
#include "../membership_io/membership_io.h"

namespace GenericHdf5IO
{
namespace
{
using IOHelpers::HdfGuard;
using IOHelpers::HdfPathExists;
using IOHelpers::HdfSilenceErrors;
using IOHelpers::ThrowIfAnyRankFailed;

constexpr hsize_t CHUNK_ROWS = 256 * 1024;
constexpr double BOX_REL_TOL = 1.0e-4;

bool FileExists(const std::string &path)
{
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

std::string JoinPath(const std::string &dir, const std::string &name)
{
  if (!name.empty() && name[0] == '/')
    return name;
  if (dir.empty())
    return name;
  return dir + "/" + name;
}

/* Parses s as a number if all of it is one. */
bool ParseNumber(const std::string &s, double &value)
{
  if (s.empty())
    return false;
  char *end = nullptr;
  errno = 0;
  value = std::strtod(s.c_str(), &end);
  return errno == 0 && end != s.c_str() && *end == '\0';
}

/* Reads all elements of a numeric attribute as doubles. */
std::vector<double> ReadAttributeArray(hid_t file, const std::string &spec, const std::string &filename,
                                       const std::string &parameter)
{
  std::string object, name;
  MembershipIO::ParseAttributeSpec(spec, object, name);
  if ((object != "/" && !HdfPathExists(file, object)) ||
      H5Aexists_by_name(file, object.c_str(), name.c_str(), H5P_DEFAULT) <= 0)
    throw std::runtime_error(parameter + ": attribute '" + spec + "' not found in " + filename);

  HdfGuard attr(H5Aopen_by_name(file, object.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  HdfGuard atype(H5Aget_type(attr.id), H5Tclose);
  H5T_class_t cls = H5Tget_class(atype.id);
  if (cls != H5T_INTEGER && cls != H5T_FLOAT)
    throw std::runtime_error(parameter + ": attribute '" + spec + "' in " + filename + " is not numeric");
  HdfGuard aspace(H5Aget_space(attr.id), H5Sclose);
  hssize_t n = H5Sget_simple_extent_npoints(aspace.id);
  if (n < 1)
    throw std::runtime_error(parameter + ": attribute '" + spec + "' in " + filename + " is empty");
  std::vector<double> values(static_cast<size_t>(n));
  if (H5Aread(attr.id, H5T_NATIVE_DOUBLE, values.data()) < 0)
    throw std::runtime_error(parameter + ": failed to read attribute '" + spec + "' in " + filename);
  return values;
}

/* A header value given as a number or as a single-valued attribute. */
double ReadHeaderValue(hid_t file, const std::string &setting, const std::string &filename,
                       const std::string &parameter)
{
  double value;
  if (ParseNumber(setting, value))
    return value;
  if (setting.empty())
    throw std::runtime_error(parameter + " is empty; give a number or an attribute such as /Header@Time");
  std::vector<double> v = ReadAttributeArray(file, setting, filename, parameter);
  if (v.size() != 1)
    throw std::runtime_error(parameter + ": attribute '" + setting + "' in " + filename + " has " +
                             std::to_string(v.size()) + " values, expected 1");
  return v[0];
}

/* Number of rows of a dataset, checking its shape: (N) or (N, 1) when
 * ncols == 1, (N, ncols) otherwise. */
uint64_t InspectDataset(hid_t file, const std::string &path, int ncols, bool want_integer, const std::string &filename,
                        bool *is_unsigned_64 = nullptr)
{
  if (!HdfPathExists(file, path))
    throw std::runtime_error("Missing dataset '" + path + "' in " + filename);
  HdfGuard dset(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose);
  if (dset.id < 0)
    throw std::runtime_error("Failed to open dataset '" + path + "' in " + filename);
  HdfGuard dtype(H5Dget_type(dset.id), H5Tclose);
  H5T_class_t cls = H5Tget_class(dtype.id);
  if (want_integer && cls != H5T_INTEGER)
    throw std::runtime_error("Dataset '" + path + "' in " + filename + " must have an integer datatype");
  if (!want_integer && cls != H5T_INTEGER && cls != H5T_FLOAT)
    throw std::runtime_error("Dataset '" + path + "' in " + filename + " must be numeric");
  if (is_unsigned_64)
    *is_unsigned_64 = (H5Tget_sign(dtype.id) == H5T_SGN_NONE && H5Tget_size(dtype.id) >= 8);

  HdfGuard space(H5Dget_space(dset.id), H5Sclose);
  if (H5Sget_simple_extent_type(space.id) == H5S_NULL)
    return 0;
  int ndims = H5Sget_simple_extent_ndims(space.id);
  hsize_t dims[2] = {0, 0};
  if (ndims < 1 || ndims > 2)
    throw std::runtime_error("Dataset '" + path + "' in " + filename + " must be 1D or 2D, got " +
                             std::to_string(ndims) + "D");
  H5Sget_simple_extent_dims(space.id, dims, nullptr);
  bool ok = (ncols == 1) ? (ndims == 1 || dims[1] == 1) : (ndims == 2 && dims[1] == static_cast<hsize_t>(ncols));
  if (!ok)
  {
    std::ostringstream oss;
    oss << "Dataset '" << path << "' in " << filename << " has shape (" << dims[0];
    if (ndims == 2)
      oss << ", " << dims[1];
    oss << "), expected (N" << (ncols == 1 ? "" : ", " + std::to_string(ncols)) << ")";
    throw std::runtime_error(oss.str());
  }
  return static_cast<uint64_t>(dims[0]);
}

/* Reads rows [offset, offset + count) of a 1D or (N, ncols) dataset. */
void ReadRows(hid_t file, const std::string &path, int ncols, hid_t memtype, hsize_t offset, hsize_t count, void *buf,
              const std::string &filename)
{
  HdfGuard dset(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose);
  if (dset.id < 0)
    throw std::runtime_error("Failed to open dataset '" + path + "' in " + filename);
  HdfGuard fspace(H5Dget_space(dset.id), H5Sclose);
  int ndims = H5Sget_simple_extent_ndims(fspace.id);
  hsize_t start[2] = {offset, 0};
  hsize_t cnt[2] = {count, static_cast<hsize_t>(ncols)};
  if (ndims == 1)
    cnt[1] = 1;
  if (H5Sselect_hyperslab(fspace.id, H5S_SELECT_SET, start, nullptr, cnt, nullptr) < 0)
    throw std::runtime_error("Hyperslab selection failed for '" + path + "' in " + filename);
  HdfGuard mspace(H5Screate_simple(ndims, cnt, nullptr), H5Sclose);
  if (H5Dread(dset.id, memtype, mspace.id, fspace.id, H5P_DEFAULT, buf) < 0)
    throw std::runtime_error("Failed reading '" + path + "' from " + filename);
}

/* Particles of one type in one file, and where they sit in the concatenation
 * of all types of all files. */
struct Segment_t
{
  int64_t file_index;
  int64_t type_index; // index into SnapshotParticleTypes
  int64_t num_rows;
  int64_t first_row;
  int64_t id_u64;    // 1 if the ID dataset is unsigned 64-bit
  int64_t has_mass;  // 1 to read the mass dataset, 0 to use mass_value
  double mass_value; // raw mass from the mass table
};

/* Values shared by all ranks for one snapshot. */
struct Header_t
{
  double a, omega_m, omega_l, h;
  double length, velocity, mass, energy; // conversion factors to HBT units
};

std::string GroupOf(size_t type_index)
{
  if (!HBTConfig.SnapshotParticleGroups.empty())
    return HBTConfig.SnapshotParticleGroups[type_index];
  return "PartType" + std::to_string(HBTConfig.SnapshotParticleTypes[type_index]);
}

std::string DatasetPath(size_t type_index, const std::string &name)
{
  std::string g = GroupOf(type_index);
  if (g.empty() || g == "/")
    return name;
  return g + "/" + name;
}

bool NeedsInternalEnergy(int type)
{
#if !defined(DM_ONLY) && defined(HAS_THERMAL_ENERGY)
  return type == TypeGas;
#else
  (void)type;
  return false;
#endif
}

/* Root rank: finds the files, reads the header values and checks every dataset. */
void InspectSnapshot(int snapshot_id, std::vector<std::string> &file_names, std::vector<Segment_t> &segments,
                     Header_t &header)
{
  std::string snapshot_name;
  if (!HBTConfig.SnapshotNameList.empty() && snapshot_id >= 0 &&
      snapshot_id < static_cast<int>(HBTConfig.SnapshotNameList.size()))
    snapshot_name = HBTConfig.SnapshotNameList[snapshot_id];

  bool uses_file = false;
  const std::string &pattern = HBTConfig.SnapshotFileNamePattern;
  std::string first = JoinPath(HBTConfig.SnapshotPath,
                               MembershipIO::ExpandFileNamePattern(pattern, snapshot_id, snapshot_name, 0, uses_file));
  if (!uses_file)
    file_names.push_back(first);
  else
    for (int ifile = 0;; ifile++)
    {
      std::string name =
        JoinPath(HBTConfig.SnapshotPath,
                 MembershipIO::ExpandFileNamePattern(pattern, snapshot_id, snapshot_name, ifile, uses_file));
      if (!FileExists(name))
        break;
      file_names.push_back(name);
    }
  if (file_names.empty() || !FileExists(file_names[0]))
    throw std::runtime_error("Failed to open snapshot file " + first + " (SnapshotFileNamePattern " + pattern + ")");

  const size_t ntypes = HBTConfig.SnapshotParticleTypes.size();
  std::vector<double> mass_table;
  {
    HdfGuard file(H5Fopen(file_names[0].c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (file.id < 0)
      throw std::runtime_error("Failed to open snapshot file " + file_names[0]);
    const std::string &f0 = file_names[0];
    header.a = ReadHeaderValue(file.id, HBTConfig.SnapshotScaleFactor, f0, "SnapshotScaleFactor");
    header.omega_m = ReadHeaderValue(file.id, HBTConfig.SnapshotOmegaM0, f0, "SnapshotOmegaM0");
    header.omega_l = ReadHeaderValue(file.id, HBTConfig.SnapshotOmegaLambda0, f0, "SnapshotOmegaLambda0");
    if (!(header.a > 0))
      throw std::runtime_error("Scale factor read from SnapshotScaleFactor must be positive, got " +
                               std::to_string(header.a));

    const bool need_h = HBTConfig.SnapshotLengthHExponent != 0 || HBTConfig.SnapshotVelocityHExponent != 0 ||
                        HBTConfig.SnapshotMassHExponent != 0 || HBTConfig.SnapshotInternalEnergyHExponent != 0;
    header.h = need_h ? ReadHeaderValue(file.id, HBTConfig.SnapshotHubbleParam, f0, "SnapshotHubbleParam") : 1.0;
    if (!(header.h > 0))
      throw std::runtime_error("SnapshotHubbleParam must be positive, got " + std::to_string(header.h));

    header.length = ConversionFactor(HBTConfig.SnapshotLengthFactor, HBTConfig.SnapshotLengthAExponent,
                                     HBTConfig.SnapshotLengthHExponent, header.a, header.h);
    header.velocity = ConversionFactor(HBTConfig.SnapshotVelocityFactor, HBTConfig.SnapshotVelocityAExponent,
                                       HBTConfig.SnapshotVelocityHExponent, header.a, header.h);
    header.mass = ConversionFactor(HBTConfig.SnapshotMassFactor, HBTConfig.SnapshotMassAExponent,
                                   HBTConfig.SnapshotMassHExponent, header.a, header.h);
    header.energy = ConversionFactor(HBTConfig.SnapshotInternalEnergyFactor, HBTConfig.SnapshotInternalEnergyAExponent,
                                     HBTConfig.SnapshotInternalEnergyHExponent, header.a, header.h);

    if (!HBTConfig.SnapshotBoxSize.empty())
    {
      double box_raw = ReadHeaderValue(file.id, HBTConfig.SnapshotBoxSize, f0, "SnapshotBoxSize");
      double box = box_raw * header.length;
      if (std::abs(box - HBTConfig.BoxSize) > BOX_REL_TOL * HBTConfig.BoxSize)
      {
        std::ostringstream oss;
        oss << std::setprecision(10) << "Box size mismatch: SnapshotBoxSize gives " << box_raw
            << " in file units = " << box << " in HBT units, but BoxSize is " << HBTConfig.BoxSize
            << ". Check SnapshotLengthFactor and its exponents.";
        throw std::runtime_error(oss.str());
      }
    }
    if (!HBTConfig.SnapshotMassTableAttribute.empty())
      mass_table = ReadAttributeArray(file.id, HBTConfig.SnapshotMassTableAttribute, f0, "SnapshotMassTableAttribute");
  }

  int64_t first_row = 0;
  for (size_t ifile = 0; ifile < file_names.size(); ifile++)
  {
    const std::string &fname = file_names[ifile];
    HdfGuard file(H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (file.id < 0)
      throw std::runtime_error("Failed to open snapshot file " + fname);

    for (size_t k = 0; k < ntypes; k++)
    {
      const int type = HBTConfig.SnapshotParticleTypes[k];
      const std::string group = GroupOf(k);
      if (!group.empty() && group != "/" && !HdfPathExists(file.id, group))
        continue; // no particles of this type in this file

      bool id_u64 = false;
      uint64_t n = InspectDataset(file.id, DatasetPath(k, HBTConfig.SnapshotIdDataset), 1, true, fname, &id_u64);
      auto check = [&](const std::string &name, int ncols) {
        uint64_t m = InspectDataset(file.id, DatasetPath(k, name), ncols, false, fname);
        if (m != n)
          throw std::runtime_error("Dataset '" + DatasetPath(k, name) + "' in " + fname + " has " + std::to_string(m) +
                                   " rows, but '" + DatasetPath(k, HBTConfig.SnapshotIdDataset) + "' has " +
                                   std::to_string(n));
      };
      check(HBTConfig.SnapshotPositionDataset, 3);
      check(HBTConfig.SnapshotVelocityDataset, 3);

      int64_t has_mass = 0;
      double mass_value = 0;
      if (HdfPathExists(file.id, DatasetPath(k, HBTConfig.SnapshotMassDataset)))
      {
        check(HBTConfig.SnapshotMassDataset, 1);
        has_mass = 1;
      }
      else
      {
        if (static_cast<size_t>(type) < mass_table.size())
          mass_value = mass_table[type];
        if (!(mass_value > 0) && n > 0)
          throw std::runtime_error("No mass for particle type " + std::to_string(type) + " in " + fname +
                                   ": dataset '" + DatasetPath(k, HBTConfig.SnapshotMassDataset) +
                                   "' does not exist and " +
                                   (HBTConfig.SnapshotMassTableAttribute.empty()
                                      ? std::string("SnapshotMassTableAttribute is not set")
                                      : "entry " + std::to_string(type) + " of SnapshotMassTableAttribute (" +
                                          HBTConfig.SnapshotMassTableAttribute + ") is missing or zero"));
      }
      if (NeedsInternalEnergy(type))
        check(HBTConfig.SnapshotInternalEnergyDataset, 1);

      if (n > 0)
      {
        segments.push_back(Segment_t{static_cast<int64_t>(ifile), static_cast<int64_t>(k), static_cast<int64_t>(n),
                                     first_row, id_u64 ? 1 : 0, has_mass, mass_value});
        first_row += static_cast<int64_t>(n);
      }
    }
  }
}

} // namespace

double ConversionFactor(double factor, double a_exponent, double h_exponent, double a, double h)
{
  return factor * std::pow(a, a_exponent) * std::pow(h, h_exponent);
}

void GenericHdf5Reader_t::LoadSnapshot(MpiWorker_t &world, int snapshotId, std::vector<Particle_t> &Particles,
                                       Cosmology_t &Cosmology)
{
  Particles.clear();
  const int root = 0;

  std::vector<std::string> file_names;
  std::vector<Segment_t> segments;
  Header_t header{};
  std::string root_error;

  if (world.rank() == root)
  {
    HdfSilenceErrors silence_hdf5;
    try
    {
      InspectSnapshot(snapshotId, file_names, segments, header);
      std::vector<int64_t> per_type(HBTConfig.SnapshotParticleTypes.size(), 0);
      for (const auto &s : segments)
        per_type[s.type_index] += s.num_rows;
      std::cout << "Reading generic_hdf5 snapshot " << snapshotId << ": " << file_names.size()
                << " file(s), a = " << header.a << ", particles per type:";
      for (size_t k = 0; k < per_type.size(); k++)
        std::cout << " " << HBTConfig.SnapshotParticleTypes[k] << ":" << per_type[k];
      std::cout << std::endl;
    }
    catch (const std::exception &e)
    {
      root_error = e.what();
    }
  }
  ThrowIfAnyRankFailed(world, root_error);

  /* Share the file list, header and segment table with every rank. */
  world.SyncVectorString(file_names, root);
  {
    double h[8] = {header.a,      header.omega_m,  header.omega_l, header.h,
                   header.length, header.velocity, header.mass,    header.energy};
    MPI_Bcast(h, 8, MPI_DOUBLE, root, world.Communicator);
    header = Header_t{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]};

    std::vector<int64_t> ints;
    std::vector<double> masses;
    if (world.rank() == root)
      for (const auto &s : segments)
      {
        ints.insert(ints.end(), {s.file_index, s.type_index, s.num_rows, s.first_row, s.id_u64, s.has_mass});
        masses.push_back(s.mass_value);
      }
    world.SyncContainer(ints, MPI_INT64_T, root);
    world.SyncContainer(masses, MPI_DOUBLE, root);
    if (world.rank() != root)
    {
      segments.resize(masses.size());
      for (size_t i = 0; i < segments.size(); i++)
      {
        const int64_t *p = &ints[i * 6];
        segments[i] = Segment_t{p[0], p[1], p[2], p[3], p[4], p[5], masses[i]};
      }
    }
  }

  Cosmology.Set_Hz(-1.0); // recompute H(z) for this snapshot
  Cosmology.Set(header.a, header.omega_m, header.omega_l);

  const uint64_t total_rows =
    segments.empty() ? 0 : static_cast<uint64_t>(segments.back().first_row + segments.back().num_rows);
  const uint64_t nprocs = static_cast<uint64_t>(world.size());
  const uint64_t urank = static_cast<uint64_t>(world.rank());
  const uint64_t base_rows = total_rows / nprocs, rem_rows = total_rows % nprocs;
  const uint64_t row_count = base_rows + (urank < rem_rows ? 1 : 0);
  const uint64_t row_start = urank * base_rows + std::min(urank, rem_rows);
  const uint64_t row_end = row_start + row_count;
  Particles.reserve(static_cast<size_t>(row_count));

  const double box = HBTConfig.BoxSize;
  auto wrap = [box](double x) {
    if (!HBTConfig.PeriodicBoundaryOn)
      return static_cast<HBTReal>(x);
    x = std::fmod(x, box);
    if (x < 0)
      x += box;
    HBTReal r = static_cast<HBTReal>(x);
    if (r >= static_cast<HBTReal>(box)) // rounding to HBTReal can land on the upper face
      r = 0;
    return r;
  };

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
        HdfGuard file(-1, H5Fclose); // currently open file, closed on exit or error
        hid_t &file_id = file.id;
        std::vector<int64_t> ids;
        std::vector<uint64_t> uids;
        std::vector<double> pos, vel, mass, energy;
        for (const auto &seg : segments)
        {
          const uint64_t seg_begin = static_cast<uint64_t>(seg.first_row);
          const uint64_t seg_end = seg_begin + static_cast<uint64_t>(seg.num_rows);
          const uint64_t lo = std::max(seg_begin, row_start), hi = std::min(seg_end, row_end);
          if (lo >= hi)
            continue;
          const std::string &fname = file_names[seg.file_index];
          if (open_file != seg.file_index)
          {
            if (file_id >= 0)
              H5Fclose(file_id);
            file_id = H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if (file_id < 0)
              throw std::runtime_error("Failed to open snapshot file " + fname);
            open_file = seg.file_index;
          }
          const size_t k = static_cast<size_t>(seg.type_index);
          const int type = HBTConfig.SnapshotParticleTypes[k];
          const HBTInt id_offset = HBTConfig.SnapshotTypeIdOffsets.empty() ? 0 : HBTConfig.SnapshotTypeIdOffsets[k];
          const bool read_energy = NeedsInternalEnergy(type);

          for (uint64_t done = lo; done < hi;)
          {
            const hsize_t n = std::min<hsize_t>(CHUNK_ROWS, static_cast<hsize_t>(hi - done));
            const hsize_t off = static_cast<hsize_t>(done - seg_begin);
            pos.resize(3 * n);
            vel.resize(3 * n);
            ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotPositionDataset), 3, H5T_NATIVE_DOUBLE, off, n,
                     pos.data(), fname);
            ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotVelocityDataset), 3, H5T_NATIVE_DOUBLE, off, n,
                     vel.data(), fname);
            if (seg.id_u64)
            {
              uids.resize(n);
              ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotIdDataset), 1, H5T_NATIVE_UINT64, off, n, uids.data(),
                       fname);
              ids.resize(n);
              for (hsize_t i = 0; i < n; i++)
              {
                if (uids[i] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                  throw std::runtime_error("Particle ID " + std::to_string(uids[i]) + " in " + fname +
                                           " does not fit in a signed 64-bit integer");
                ids[i] = static_cast<int64_t>(uids[i]);
              }
            }
            else
            {
              ids.resize(n);
              ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotIdDataset), 1, H5T_NATIVE_INT64, off, n, ids.data(),
                       fname);
            }
            if (seg.has_mass)
            {
              mass.resize(n);
              ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotMassDataset), 1, H5T_NATIVE_DOUBLE, off, n,
                       mass.data(), fname);
            }
            if (read_energy)
            {
              energy.resize(n);
              ReadRows(file_id, DatasetPath(k, HBTConfig.SnapshotInternalEnergyDataset), 1, H5T_NATIVE_DOUBLE, off, n,
                       energy.data(), fname);
            }

            for (hsize_t i = 0; i < n; i++)
            {
              const int64_t id = ids[i] + static_cast<int64_t>(id_offset);
              if (id < 0)
                throw std::runtime_error("Negative particle ID " + std::to_string(id) + " (type " +
                                         std::to_string(type) + ") in " + fname);
              if (id > static_cast<int64_t>(std::numeric_limits<HBTInt>::max()))
                throw std::runtime_error("Particle ID " + std::to_string(id) + " in " + fname +
                                         " overflows HBTInt; rebuild with -DHBT_INT8=ON");
              Particle_t p(static_cast<HBTInt>(id));
              for (int d = 0; d < 3; d++)
              {
                p.ComovingPosition[d] = wrap(pos[3 * i + d] * header.length);
                p.PhysicalVelocity[d] = vel[3 * i + d] * header.velocity;
              }
              p.Mass = (seg.has_mass ? mass[i] : seg.mass_value) * header.mass;
#ifndef DM_ONLY
              p.Type = static_cast<ParticleType_t>(type);
#ifdef HAS_THERMAL_ENERGY
              p.InternalEnergy = read_energy ? static_cast<HBTReal>(energy[i] * header.energy) : 0;
#endif
#endif
              Particles.push_back(p);
            }
            done += n;
          }
        }
      }
      catch (const std::exception &e)
      {
        local_error = e.what();
      }
    }
    ThrowIfAnyRankFailed(world, local_error);
  }
}

} // namespace GenericHdf5IO
