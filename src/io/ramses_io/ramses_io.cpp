#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "ramses_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

#include "../../config_parser.h"
#include "../../mymath.h"
#include "../io_helpers.h"

namespace RamsesIO
{
namespace
{
using IOHelpers::ThrowIfAnyRankFailed;

constexpr int8_t RAMSES_FAM_DM = 1;
constexpr size_t PART_CHUNK_ELEMS = 262144;
constexpr double BOX_REL_TOL = 1.0e-4;

struct FileCloser
{
  void operator()(FILE *fp) const
  {
    if (fp)
      std::fclose(fp);
  }
};
using UniqueFile = std::unique_ptr<FILE, FileCloser>;

std::string Trim(const std::string &s)
{
  const std::string ws = " \t\r\n";
  size_t b = s.find_first_not_of(ws);
  if (b == std::string::npos)
    return "";
  size_t e = s.find_last_not_of(ws);
  return s.substr(b, e - b + 1);
}

std::string FormatFiveDigit(int n)
{
  std::ostringstream oss;
  oss << std::setw(5) << std::setfill('0') << n;
  return oss.str();
}

bool IsAllDigits(const std::string &s)
{
  if (s.empty())
    return false;
  for (unsigned char c : s)
  {
    if (!std::isdigit(c))
      return false;
  }
  return true;
}

void ResolveSnapshotNames(int snapshotId, std::string &dir_name, std::string &id_tag)
{
  if (snapshotId < 0)
    throw std::runtime_error("RAMSES snapshotId must be non-negative, got " + std::to_string(snapshotId));

  if (HBTConfig.SnapshotNameList.empty())
  {
    id_tag = FormatFiveDigit(snapshotId);
    dir_name = "output_" + id_tag;
    return;
  }

  if (snapshotId >= static_cast<int>(HBTConfig.SnapshotNameList.size()))
  {
    throw std::runtime_error("RAMSES snapshotId " + std::to_string(snapshotId) +
                             " out of bounds for SnapshotNameList of size " +
                             std::to_string(HBTConfig.SnapshotNameList.size()));
  }

  std::string entry = Trim(HBTConfig.SnapshotNameList[snapshotId]);
  if (entry.empty())
    throw std::runtime_error("Empty SnapshotNameList entry at snapshotId " + std::to_string(snapshotId));

  if (entry.compare(0, 7, "output_") == 0 && entry.size() > 7)
  {
    dir_name = entry;
    id_tag = entry.substr(7);
  }
  else if (IsAllDigits(entry))
  {
    if (entry.size() < 5)
      id_tag = std::string(5 - entry.size(), '0') + entry;
    else
      id_tag = entry;
    dir_name = "output_" + id_tag;
  }
  else
  {
    dir_name = entry;
    size_t pos = entry.find_last_of('_');
    if (pos != std::string::npos && pos + 1 < entry.size())
      id_tag = entry.substr(pos + 1);
    else
      id_tag = entry;
  }
}

double ParseDoubleStrict(const std::string &raw, const std::string &filename, const std::string &field)
{
  std::string s = Trim(raw);
  if (s.empty())
    throw std::runtime_error("Empty numeric value for '" + field + "' in " + filename);

  for (char &c : s)
  {
    if (c == 'd' || c == 'D')
      c = 'E';
  }

  size_t idx = 0;
  double val = 0.0;
  try
  {
    val = std::stod(s, &idx);
  }
  catch (const std::exception &)
  {
    throw std::runtime_error("Invalid floating-point value '" + raw + "' for '" + field + "' in " + filename);
  }
  if (idx != s.size() || !std::isfinite(val))
    throw std::runtime_error("Invalid floating-point value '" + raw + "' for '" + field + "' in " + filename);

  return val;
}

long long ParseIntStrict(const std::string &raw, const std::string &filename, const std::string &field)
{
  std::string s = Trim(raw);
  if (s.empty())
    throw std::runtime_error("Empty integer value for '" + field + "' in " + filename);

  size_t idx = 0;
  long long val = 0;
  try
  {
    val = std::stoll(s, &idx, 10);
  }
  catch (const std::exception &)
  {
    throw std::runtime_error("Invalid integer value '" + raw + "' for '" + field + "' in " + filename);
  }
  if (idx != s.size())
    throw std::runtime_error("Invalid integer value '" + raw + "' for '" + field + "' in " + filename);

  return val;
}

bool NamelistExplicitlyNonCosmo(const std::string &snap_dir)
{
  std::ifstream ifs(snap_dir + "/namelist.txt");
  if (!ifs.is_open())
    return false;

  std::string line;
  while (std::getline(ifs, line))
  {
    size_t bang = line.find('!');
    if (bang != std::string::npos)
      line.erase(bang);
    std::string low;
    low.reserve(line.size());
    for (unsigned char c : line)
    {
      if (!std::isspace(c))
        low.push_back(static_cast<char>(std::tolower(c)));
    }
    size_t pos = low.find("cosmo=");
    if (pos != std::string::npos)
    {
      if (pos == 0 || (!std::isalnum(static_cast<unsigned char>(low[pos - 1])) && low[pos - 1] != '_'))
      {
        std::string rhs = low.substr(pos + 6);
        if (rhs.compare(0, 7, ".false.") == 0 || rhs.compare(0, 1, "f") == 0)
          return true;
      }
    }
  }
  return false;
}

RamsesInfo_t ReadInfoFile(const std::string &snap_dir, const std::string &info_path)
{
  std::ifstream ifs(info_path);
  if (!ifs.is_open())
    throw std::runtime_error("Failed to open RAMSES info file: " + info_path);

  RamsesInfo_t info;
  bool seen_ncpu = false, seen_ndim = false, seen_levelmax = false;
  bool seen_boxlen = false, seen_aexp = false, seen_H0 = false;
  bool seen_omega_m = false, seen_omega_l = false;
  bool seen_unit_l = false, seen_unit_d = false, seen_unit_t = false;

  std::string line;
  while (std::getline(ifs, line))
  {
    std::string trimmed = Trim(line);
    if (trimmed.empty())
      continue;

    size_t eq = trimmed.find('=');
    if (eq == std::string::npos)
      continue;

    std::string key = Trim(trimmed.substr(0, eq));
    std::string val = Trim(trimmed.substr(eq + 1));

    if (key == "ordering type")
      break;

    if (key == "ncpu")
    {
      long long v = ParseIntStrict(val, info_path, key);
      if (v <= 0 || v > std::numeric_limits<int>::max())
        throw std::runtime_error("Invalid ncpu=" + val + " in " + info_path);
      info.ncpu = static_cast<int>(v);
      seen_ncpu = true;
    }
    else if (key == "ndim")
    {
      long long v = ParseIntStrict(val, info_path, key);
      info.ndim = static_cast<int>(v);
      seen_ndim = true;
    }
    else if (key == "levelmin")
    {
      info.levelmin = static_cast<int>(ParseIntStrict(val, info_path, key));
    }
    else if (key == "levelmax")
    {
      long long v = ParseIntStrict(val, info_path, key);
      if (v < 0 || v > 1000)
        throw std::runtime_error("Invalid levelmax=" + val + " in " + info_path);
      info.levelmax = static_cast<int>(v);
      seen_levelmax = true;
    }
    else if (key == "boxlen")
    {
      info.boxlen = ParseDoubleStrict(val, info_path, key);
      seen_boxlen = true;
    }
    else if (key == "time")
    {
      info.time = ParseDoubleStrict(val, info_path, key);
    }
    else if (key == "aexp")
    {
      info.aexp = ParseDoubleStrict(val, info_path, key);
      seen_aexp = true;
    }
    else if (key == "H0")
    {
      info.H0 = ParseDoubleStrict(val, info_path, key);
      seen_H0 = true;
    }
    else if (key == "omega_m")
    {
      info.omega_m = ParseDoubleStrict(val, info_path, key);
      seen_omega_m = true;
    }
    else if (key == "omega_l")
    {
      info.omega_l = ParseDoubleStrict(val, info_path, key);
      seen_omega_l = true;
    }
    else if (key == "omega_k")
    {
      info.omega_k = ParseDoubleStrict(val, info_path, key);
      info.has_omega_k = true;
    }
    else if (key == "omega_b")
    {
      info.omega_b = ParseDoubleStrict(val, info_path, key);
    }
    else if (key == "unit_l")
    {
      info.unit_l = ParseDoubleStrict(val, info_path, key);
      seen_unit_l = true;
    }
    else if (key == "unit_d")
    {
      info.unit_d = ParseDoubleStrict(val, info_path, key);
      seen_unit_d = true;
    }
    else if (key == "unit_t")
    {
      info.unit_t = ParseDoubleStrict(val, info_path, key);
      seen_unit_t = true;
    }
  }

  auto require_seen = [&](bool flag, const char *name) {
    if (!flag)
      throw std::runtime_error("Missing required field '" + std::string(name) + "' in " + info_path);
  };
  require_seen(seen_ncpu, "ncpu");
  require_seen(seen_ndim, "ndim");
  require_seen(seen_levelmax, "levelmax");
  require_seen(seen_boxlen, "boxlen");
  require_seen(seen_aexp, "aexp");
  require_seen(seen_H0, "H0");
  require_seen(seen_omega_m, "omega_m");
  require_seen(seen_omega_l, "omega_l");
  require_seen(seen_unit_l, "unit_l");
  require_seen(seen_unit_d, "unit_d");
  require_seen(seen_unit_t, "unit_t");

  if (info.ndim != 3)
    throw std::runtime_error("RAMSES ndim must be 3 in " + info_path + ", got " + std::to_string(info.ndim));

  /* Detect non-cosmological runs:
   * 1. Explicit cosmo=.false. in namelist.txt (if present).
   * 2. Non-positive scale factor, Hubble constant, matter density, boxlen, or CGS units.
   * 3. RAMSES cosmo=.false. uninitialised defaults from amr/amr_parameters.f90:137-141
   *    (omega_m=1, omega_l=0, H0=1, aexp=1).
   * 4. Violation of Friedmann flatness/curvature sum omega_m + omega_l + omega_k == 1
   *    enforced by RAMSES friedman() in amr/init_time.f90:793 for cosmo=.true. runs.
   */
  if (NamelistExplicitlyNonCosmo(snap_dir))
    throw std::runtime_error("Non-cosmological RAMSES run (cosmo=.false. in namelist.txt) is not supported: " +
                             info_path);

  if (info.aexp <= 0.0 || info.H0 <= 0.0 || info.omega_m <= 0.0 || info.boxlen <= 0.0 || info.unit_l <= 0.0 ||
      info.unit_d <= 0.0 || info.unit_t <= 0.0)
  {
    throw std::runtime_error("Non-cosmological or invalid parameters in RAMSES info file " + info_path);
  }

  if (std::abs(info.H0 - 1.0) < 1.0e-9 && std::abs(info.aexp - 1.0) < 1.0e-9 && std::abs(info.omega_m - 1.0) < 1.0e-9 &&
      std::abs(info.omega_l) < 1.0e-9)
  {
    throw std::runtime_error(
      "Non-cosmological RAMSES output detected in " + info_path +
      " (H0=1, aexp=1, omega_m=1, omega_l=0 matches RAMSES cosmo=.false. defaults); only cosmo=.true. runs are "
      "supported");
  }

  if (info.has_omega_k && std::abs(info.omega_m + info.omega_l + info.omega_k - 1.0) > 1.0e-2)
  {
    throw std::runtime_error("Non-cosmological or inconsistent Friedmann parameters (omega_m + omega_l + omega_k != 1) "
                             "in " +
                             info_path);
  }

  return info;
}

int TypeCodeByteSize(char code, const std::string &desc_path, const std::string &col_name)
{
  /* Type codes written by RAMSES io/dump_utils.f90:
   *   'd' real64 (8), 'f' real32 (4), 'q' int64 (8), 'i' int32 (4),
   *   'h' int16 (2), 'b' int8 (1), '?' default logical (4).
   */
  switch (code)
  {
  case 'd':
  case 'q':
    return 8;
  case 'f':
  case 'i':
  case '?':
    return 4;
  case 'h':
    return 2;
  case 'b':
    return 1;
  default:
    throw std::runtime_error("Unsupported type code '" + std::string(1, code) + "' for column '" + col_name + "' in " +
                             desc_path);
  }
}

struct DescriptorLayout_t
{
  std::vector<RamsesColumn_t> columns;
  int col_pos[3] = {-1, -1, -1};
  int col_vel[3] = {-1, -1, -1};
  int col_mass = -1;
  int col_identity = -1;
  int col_family = -1;
};

DescriptorLayout_t ReadPartDescriptor(const std::string &desc_path)
{
  std::ifstream ifs(desc_path);
  if (!ifs.is_open())
  {
    throw std::runtime_error("Missing or unreadable RAMSES particle descriptor " + desc_path +
                             " (pre-2017 RAMSES format without part_file_descriptor.txt is not supported)");
  }

  bool seen_version = false;
  DescriptorLayout_t layout;

  std::string line;
  while (std::getline(ifs, line))
  {
    std::string trimmed = Trim(line);
    if (trimmed.empty())
      continue;

    if (trimmed[0] == '#')
    {
      std::string comment = Trim(trimmed.substr(1));
      if (comment.compare(0, 8, "version:") == 0)
      {
        long long ver = ParseIntStrict(comment.substr(8), desc_path, "version");
        if (ver != 1)
        {
          throw std::runtime_error("Unsupported part_file_descriptor.txt version " + std::to_string(ver) + " in " +
                                   desc_path + " (expected version 1)");
        }
        seen_version = true;
      }
      continue;
    }

    size_t c1 = trimmed.find(',');
    size_t c2 = (c1 == std::string::npos) ? std::string::npos : trimmed.find(',', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos || trimmed.find(',', c2 + 1) != std::string::npos)
      throw std::runtime_error("Malformed line '" + trimmed + "' in " + desc_path);

    std::string s_ivar = Trim(trimmed.substr(0, c1));
    std::string s_name = Trim(trimmed.substr(c1 + 1, c2 - c1 - 1));
    std::string s_type = Trim(trimmed.substr(c2 + 1));

    if (s_name.empty() || s_type.size() != 1)
      throw std::runtime_error("Malformed column entry '" + trimmed + "' in " + desc_path);

    long long ivar = ParseIntStrict(s_ivar, desc_path, s_name);
    int expected_ivar = static_cast<int>(layout.columns.size()) + 1;
    if (ivar != expected_ivar)
    {
      throw std::runtime_error("Out-of-sequence column index ivar=" + std::to_string(ivar) + " (expected " +
                               std::to_string(expected_ivar) + ") for '" + s_name + "' in " + desc_path);
    }

    RamsesColumn_t col;
    col.ivar = static_cast<int>(ivar);
    col.name = s_name;
    col.type_code = s_type[0];
    col.elem_size = TypeCodeByteSize(col.type_code, desc_path, col.name);

    int idx = static_cast<int>(layout.columns.size());
    auto bind_unique = [&](int &slot) {
      if (slot != -1)
        throw std::runtime_error("Duplicate column '" + col.name + "' in " + desc_path);
      slot = idx;
    };

    if (col.name == "position_x")
      bind_unique(layout.col_pos[0]);
    else if (col.name == "position_y")
      bind_unique(layout.col_pos[1]);
    else if (col.name == "position_z")
      bind_unique(layout.col_pos[2]);
    else if (col.name == "velocity_x")
      bind_unique(layout.col_vel[0]);
    else if (col.name == "velocity_y")
      bind_unique(layout.col_vel[1]);
    else if (col.name == "velocity_z")
      bind_unique(layout.col_vel[2]);
    else if (col.name == "mass")
      bind_unique(layout.col_mass);
    else if (col.name == "identity")
      bind_unique(layout.col_identity);
    else if (col.name == "family")
      bind_unique(layout.col_family);

    layout.columns.push_back(col);
  }

  if (!seen_version)
    throw std::runtime_error("Missing '# version: 1' header in " + desc_path);

  if (layout.col_family == -1)
  {
    throw std::runtime_error("Missing required 'family' column in " + desc_path +
                             " (pre-2017 RAMSES format without particle family is not supported)");
  }

  const char *pos_names[3] = {"position_x", "position_y", "position_z"};
  const char *vel_names[3] = {"velocity_x", "velocity_y", "velocity_z"};
  for (int d = 0; d < 3; d++)
  {
    if (layout.col_pos[d] == -1)
      throw std::runtime_error("Missing required '" + std::string(pos_names[d]) + "' column in " + desc_path);
    char tc_p = layout.columns[layout.col_pos[d]].type_code;
    if (tc_p != 'd' && tc_p != 'f')
      throw std::runtime_error("Column '" + std::string(pos_names[d]) + "' in " + desc_path +
                               " must have floating-point type ('d' or 'f')");

    if (layout.col_vel[d] == -1)
      throw std::runtime_error("Missing required '" + std::string(vel_names[d]) + "' column in " + desc_path);
    char tc_v = layout.columns[layout.col_vel[d]].type_code;
    if (tc_v != 'd' && tc_v != 'f')
      throw std::runtime_error("Column '" + std::string(vel_names[d]) + "' in " + desc_path +
                               " must have floating-point type ('d' or 'f')");
  }

  if (layout.col_mass == -1)
    throw std::runtime_error("Missing required 'mass' column in " + desc_path);
  char tc_m = layout.columns[layout.col_mass].type_code;
  if (tc_m != 'd' && tc_m != 'f')
    throw std::runtime_error("Column 'mass' in " + desc_path + " must have floating-point type ('d' or 'f')");

  if (layout.col_identity == -1)
    throw std::runtime_error("Missing required 'identity' column in " + desc_path);
  char tc_id = layout.columns[layout.col_identity].type_code;
  if (tc_id != 'i' && tc_id != 'q')
    throw std::runtime_error("Column 'identity' in " + desc_path +
                             " must have 32- or 64-bit integer type ('i' or 'q')");

  if (layout.columns[layout.col_family].type_code != 'b')
    throw std::runtime_error("Column 'family' in " + desc_path + " must have int8 type ('b')");

  return layout;
}

int32_t ReadRecordLead(FILE *fp, const std::string &filename, const std::string &field)
{
  int32_t marker = 0;
  if (std::fread(&marker, sizeof(int32_t), 1, fp) != 1)
    throw std::runtime_error("Truncated file " + filename + " while reading leading record marker of '" + field + "'");
  if (marker < 0)
    throw std::runtime_error("Invalid negative record marker (" + std::to_string(marker) + ") in " + filename +
                             " for field '" + field + "'");
  return marker;
}

void ReadAndVerifyRecordTrail(FILE *fp, const std::string &filename, const std::string &field, int32_t expected_lead)
{
  int32_t trail = 0;
  if (std::fread(&trail, sizeof(int32_t), 1, fp) != 1)
    throw std::runtime_error("Truncated file " + filename + " while reading trailing record marker of '" + field + "'");
  if (trail != expected_lead)
  {
    throw std::runtime_error("Record marker mismatch in " + filename + " for field '" + field + "': leading marker " +
                             std::to_string(expected_lead) + " != trailing marker " + std::to_string(trail));
  }
}

int64_t ReadHeaderScalarInt(FILE *fp, const std::string &filename, const std::string &field)
{
  int32_t lead = ReadRecordLead(fp, filename, field);
  int64_t value = 0;
  if (lead == 4)
  {
    int32_t v32 = 0;
    if (std::fread(&v32, sizeof(int32_t), 1, fp) != 1)
      throw std::runtime_error("Truncated file " + filename + " while reading header field '" + field + "'");
    value = static_cast<int64_t>(v32);
  }
  else if (lead == 8)
  {
    int64_t v64 = 0;
    if (std::fread(&v64, sizeof(int64_t), 1, fp) != 1)
      throw std::runtime_error("Truncated file " + filename + " while reading header field '" + field + "'");
    value = v64;
  }
  else
  {
    throw std::runtime_error("Unexpected record size " + std::to_string(lead) + " bytes in " + filename +
                             " for integer header field '" + field + "' (expected 4 or 8 bytes)");
  }
  ReadAndVerifyRecordTrail(fp, filename, field, lead);
  return value;
}

void SkipHeaderRecord(FILE *fp, const std::string &filename, const std::string &field, bool allow_seed_array)
{
  int32_t lead = ReadRecordLead(fp, filename, field);
  if (allow_seed_array)
  {
    if (lead < 4 || (lead % 4) != 0)
    {
      throw std::runtime_error("Unexpected record size " + std::to_string(lead) + " bytes in " + filename +
                               " for header field '" + field + "' (expected positive multiple of 4 bytes)");
    }
  }
  else
  {
    if (lead != 4 && lead != 8)
    {
      throw std::runtime_error("Unexpected record size " + std::to_string(lead) + " bytes in " + filename +
                               " for real header field '" + field + "' (expected 4 or 8 bytes)");
    }
  }
  if (fseeko(fp, static_cast<off_t>(lead), SEEK_CUR) != 0)
    throw std::runtime_error("Seek failed in " + filename + " while skipping header field '" + field + "'");
  ReadAndVerifyRecordTrail(fp, filename, field, lead);
}

inline HBTReal ConvertAndWrapPosition(double x_code, double length_scale_hbt, double box_d, HBTReal box_r)
{
  double x_d = x_code * length_scale_hbt;
  if (HBTConfig.PeriodicBoundaryOn)
    x_d = x_d - std::floor(x_d / box_d) * box_d;

  HBTReal x_r = static_cast<HBTReal>(x_d);
  if (HBTConfig.PeriodicBoundaryOn)
  {
    /* Wrap again AFTER casting to HBTReal because values within 0.5 ULP below
     * BoxSize round up to BoxSize when narrowed from double to float. */
    if (x_r >= box_r || x_r < static_cast<HBTReal>(0))
    {
      x_r = position_modulus(x_r, box_r);
      if (x_r >= box_r || x_r < static_cast<HBTReal>(0))
        x_r = static_cast<HBTReal>(0);
    }
  }
  return x_r;
}

enum class NeededFieldKind : int
{
  PosX = 0,
  PosY,
  PosZ,
  VelX,
  VelY,
  VelZ,
  Mass,
  Identity
};

struct ScheduledColumn_t
{
  off_t payload_offset;
  int col_index;
  NeededFieldKind kind;
};

void ReadPartFile(const std::string &part_path, const RamsesInfo_t &info, const DescriptorLayout_t &layout,
                  double length_scale_hbt, double vel_scale_hbt, double mass_scale_hbt,
                  std::vector<Particle_t> &Particles)
{
  UniqueFile fp(std::fopen(part_path.c_str(), "rb"));
  if (!fp)
    throw std::runtime_error("Failed to open RAMSES particle file: " + part_path);

  /* 1. Read and validate all 8 Fortran unformatted header records
   *    (pm/output_part.f90:56-67):
   *    ncpu, ndim, npart, localseed[, tracer_seed], nstar_tot, mstar_tot, mstar_lost, nsink.
   */
  int64_t ncpu_file = ReadHeaderScalarInt(fp.get(), part_path, "ncpu");
  if (ncpu_file != info.ncpu)
  {
    throw std::runtime_error("Header ncpu mismatch in " + part_path + ": file has " + std::to_string(ncpu_file) +
                             ", info file has " + std::to_string(info.ncpu));
  }

  int64_t ndim_file = ReadHeaderScalarInt(fp.get(), part_path, "ndim");
  if (ndim_file != 3)
  {
    throw std::runtime_error("Header ndim mismatch in " + part_path + ": expected 3, got " + std::to_string(ndim_file));
  }

  int64_t npart_file = ReadHeaderScalarInt(fp.get(), part_path, "npart");
  if (npart_file < 0)
    throw std::runtime_error("Negative npart=" + std::to_string(npart_file) + " in " + part_path);

  SkipHeaderRecord(fp.get(), part_path, "localseed", true);
  (void)ReadHeaderScalarInt(fp.get(), part_path, "nstar_tot");
  SkipHeaderRecord(fp.get(), part_path, "mstar_tot", false);
  SkipHeaderRecord(fp.get(), part_path, "mstar_lost", false);
  (void)ReadHeaderScalarInt(fp.get(), part_path, "nsink");

  /* 2. Pass 1 over all descriptor columns:
   *    - Validate BOTH 4-byte record markers and expected byte size (npart * elem_size)
   *      for every column in part_file_descriptor.txt.
   *    - Stream the 'family' column in bounded chunks to build a 1-bit-per-particle
   *      mask of FAM_DM (family == 1) particles.
   *    - Record payload offsets for the remaining 8 required columns.
   */
  const size_t npart = static_cast<size_t>(npart_file);
  std::vector<uint64_t> dm_bits((npart + 63) / 64, UINT64_C(0));
  size_t n_dm = 0;

  std::vector<off_t> col_offsets(layout.columns.size(), 0);
  std::vector<int8_t> fam_buf(std::min(npart, PART_CHUNK_ELEMS));

  for (size_t ic = 0; ic < layout.columns.size(); ic++)
  {
    const RamsesColumn_t &col = layout.columns[ic];
    int64_t expected_bytes = npart_file * static_cast<int64_t>(col.elem_size);
    if (expected_bytes > static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
    {
      throw std::runtime_error("Column '" + col.name + "' in " + part_path + " exceeds 32-bit Fortran record limit");
    }

    int32_t lead = ReadRecordLead(fp.get(), part_path, col.name);
    if (static_cast<int64_t>(lead) != expected_bytes)
    {
      throw std::runtime_error("Record size mismatch in " + part_path + " for field '" + col.name + "': expected " +
                               std::to_string(expected_bytes) + " bytes, got leading marker " + std::to_string(lead));
    }

    off_t payload_pos = ftello(fp.get());
    if (payload_pos < 0)
      throw std::runtime_error("ftello failed in " + part_path + " at field '" + col.name + "'");
    col_offsets[ic] = payload_pos;

    if (static_cast<int>(ic) == layout.col_family)
    {
      size_t done = 0;
      while (done < npart)
      {
        size_t chunk = std::min(PART_CHUNK_ELEMS, npart - done);
        if (std::fread(fam_buf.data(), sizeof(int8_t), chunk, fp.get()) != chunk)
          throw std::runtime_error("Truncated file " + part_path + " while reading field 'family'");

        for (size_t i = 0; i < chunk; i++)
        {
          if (fam_buf[i] == RAMSES_FAM_DM)
          {
            size_t idx = done + i;
            dm_bits[idx >> 6] |= (UINT64_C(1) << (idx & 63));
            n_dm++;
          }
        }
        done += chunk;
      }
    }
    else if (expected_bytes > 0)
    {
      if (fseeko(fp.get(), static_cast<off_t>(expected_bytes), SEEK_CUR) != 0)
        throw std::runtime_error("Seek failed in " + part_path + " while skipping field '" + col.name + "'");
    }

    ReadAndVerifyRecordTrail(fp.get(), part_path, col.name, lead);
  }

  /* Verify no trailing unparsed records exist beyond the descriptor columns. */
  int trailing_byte = std::fgetc(fp.get());
  if (trailing_byte != EOF)
    throw std::runtime_error("Unexpected extra data after last descriptor column in " + part_path);

  if (n_dm == 0)
    return;

  if (Particles.size() + n_dm > static_cast<size_t>(std::numeric_limits<HBTInt>::max()))
    throw std::runtime_error("Local DM particle count overflows HBTInt while reading " + part_path);

  const size_t base_idx = Particles.size();
  Particles.resize(base_idx + n_dm);
  Particle_t *out = Particles.data() + base_idx;

  for (size_t i = 0; i < n_dm; i++)
  {
    out[i].HostId = HBTConfig.ParticleNullGroupId;
#ifndef DM_ONLY
    out[i].Type = TypeDM;
#ifdef HAS_THERMAL_ENERGY
    out[i].InternalEnergy = 0.;
#endif
#endif
  }

  /* 3. Pass 2: stream the 8 remaining needed columns in file order in bounded
   *    chunks, keeping ONLY family == 1 (FAM_DM) entries.
   */
  std::vector<ScheduledColumn_t> schedule = {
    {col_offsets[layout.col_pos[0]], layout.col_pos[0], NeededFieldKind::PosX},
    {col_offsets[layout.col_pos[1]], layout.col_pos[1], NeededFieldKind::PosY},
    {col_offsets[layout.col_pos[2]], layout.col_pos[2], NeededFieldKind::PosZ},
    {col_offsets[layout.col_vel[0]], layout.col_vel[0], NeededFieldKind::VelX},
    {col_offsets[layout.col_vel[1]], layout.col_vel[1], NeededFieldKind::VelY},
    {col_offsets[layout.col_vel[2]], layout.col_vel[2], NeededFieldKind::VelZ},
    {col_offsets[layout.col_mass], layout.col_mass, NeededFieldKind::Mass},
    {col_offsets[layout.col_identity], layout.col_identity, NeededFieldKind::Identity},
  };
  std::sort(schedule.begin(), schedule.end(),
            [](const ScheduledColumn_t &a, const ScheduledColumn_t &b) { return a.payload_offset < b.payload_offset; });

  const double box_d = static_cast<double>(HBTConfig.BoxSize);
  const HBTReal box_r = HBTConfig.BoxSize;

  std::vector<char> raw_buf(std::min(npart, PART_CHUNK_ELEMS) * 8);

  for (const ScheduledColumn_t &item : schedule)
  {
    const RamsesColumn_t &col = layout.columns[item.col_index];
    if (fseeko(fp.get(), item.payload_offset, SEEK_SET) != 0)
      throw std::runtime_error("Seek failed in " + part_path + " for field '" + col.name + "'");

    size_t done = 0;
    size_t dm_cursor = 0;

    while (done < npart)
    {
      size_t chunk = std::min(PART_CHUNK_ELEMS, npart - done);
      if (std::fread(raw_buf.data(), static_cast<size_t>(col.elem_size), chunk, fp.get()) != chunk)
        throw std::runtime_error("Truncated file " + part_path + " while reading field '" + col.name + "'");

      const double *buf_d = reinterpret_cast<const double *>(raw_buf.data());
      const float *buf_f = reinterpret_cast<const float *>(raw_buf.data());
      const int64_t *buf_q = reinterpret_cast<const int64_t *>(raw_buf.data());
      const int32_t *buf_i = reinterpret_cast<const int32_t *>(raw_buf.data());

      for (size_t i = 0; i < chunk; i++)
      {
        size_t idx = done + i;
        if (!((dm_bits[idx >> 6] >> (idx & 63)) & UINT64_C(1)))
          continue;

        switch (item.kind)
        {
        case NeededFieldKind::PosX:
        case NeededFieldKind::PosY:
        case NeededFieldKind::PosZ: {
          int axis = static_cast<int>(item.kind) - static_cast<int>(NeededFieldKind::PosX);
          double v = (col.type_code == 'd') ? buf_d[i] : static_cast<double>(buf_f[i]);
          if (!std::isfinite(v))
            throw std::runtime_error("Non-finite value in " + part_path + " for field '" + col.name + "'");
          out[dm_cursor].ComovingPosition[axis] = ConvertAndWrapPosition(v, length_scale_hbt, box_d, box_r);
          break;
        }
        case NeededFieldKind::VelX:
        case NeededFieldKind::VelY:
        case NeededFieldKind::VelZ: {
          int axis = static_cast<int>(item.kind) - static_cast<int>(NeededFieldKind::VelX);
          double v = (col.type_code == 'd') ? buf_d[i] : static_cast<double>(buf_f[i]);
          if (!std::isfinite(v))
            throw std::runtime_error("Non-finite value in " + part_path + " for field '" + col.name + "'");
          out[dm_cursor].PhysicalVelocity[axis] = static_cast<HBTVelType>(v * vel_scale_hbt);
          break;
        }
        case NeededFieldKind::Mass: {
          double m = (col.type_code == 'd') ? buf_d[i] : static_cast<double>(buf_f[i]);
          double m_hbt = m * mass_scale_hbt;
          if (!std::isfinite(m_hbt) || m_hbt <= 0.0)
            throw std::runtime_error("Non-positive or non-finite DM mass in " + part_path + " for field 'mass'");
          out[dm_cursor].Mass = static_cast<HBTMassType>(m_hbt);
          break;
        }
        case NeededFieldKind::Identity: {
          int64_t id64 = (col.type_code == 'q') ? buf_q[i] : static_cast<int64_t>(buf_i[i]);
          if (id64 < 0)
          {
            throw std::runtime_error("Negative DM particle identity (" + std::to_string(id64) + ") in " + part_path +
                                     " (HBT requires non-negative DM particle IDs)");
          }
          if (id64 > static_cast<int64_t>(std::numeric_limits<HBTInt>::max()))
          {
            throw std::runtime_error("DM particle identity " + std::to_string(id64) + " in " + part_path +
                                     " overflows HBTInt; rebuild with -DHBT_INT8=ON");
          }
          out[dm_cursor].Id = static_cast<HBTInt>(id64);
          break;
        }
        }
        dm_cursor++;
      }
      done += chunk;
    }
  }
}

void SyncDescriptorLayout(MpiWorker_t &world, DescriptorLayout_t &layout, int root)
{
  int ncols = static_cast<int>(layout.columns.size());
  world.SyncAtom(ncols, MPI_INT, root);
  if (world.rank() != root)
    layout.columns.resize(ncols);

  std::vector<std::string> names(ncols);
  std::vector<int> ivars(ncols);
  std::vector<char> codes(ncols);
  std::vector<int> sizes(ncols);
  if (world.rank() == root)
  {
    for (int i = 0; i < ncols; i++)
    {
      names[i] = layout.columns[i].name;
      ivars[i] = layout.columns[i].ivar;
      codes[i] = layout.columns[i].type_code;
      sizes[i] = layout.columns[i].elem_size;
    }
  }
  world.SyncVectorString(names, root);
  world.SyncContainer(ivars, MPI_INT, root);
  world.SyncContainer(codes, MPI_CHAR, root);
  world.SyncContainer(sizes, MPI_INT, root);

  if (world.rank() != root)
  {
    for (int i = 0; i < ncols; i++)
    {
      layout.columns[i].name = names[i];
      layout.columns[i].ivar = ivars[i];
      layout.columns[i].type_code = codes[i];
      layout.columns[i].elem_size = sizes[i];
    }
  }

  MPI_Bcast(layout.col_pos, 3, MPI_INT, root, world.Communicator);
  MPI_Bcast(layout.col_vel, 3, MPI_INT, root, world.Communicator);
  world.SyncAtom(layout.col_mass, MPI_INT, root);
  world.SyncAtom(layout.col_identity, MPI_INT, root);
  world.SyncAtom(layout.col_family, MPI_INT, root);
}

void SyncRamsesInfo(MpiWorker_t &world, RamsesInfo_t &info, int root)
{
  int ints[4] = {info.ncpu, info.ndim, info.levelmin, info.levelmax};
  double dbls[11] = {info.boxlen,  info.time,    info.aexp,   info.H0,     info.omega_m, info.omega_l,
                     info.omega_k, info.omega_b, info.unit_l, info.unit_d, info.unit_t};
  MPI_Bcast(ints, 4, MPI_INT, root, world.Communicator);
  MPI_Bcast(dbls, 11, MPI_DOUBLE, root, world.Communicator);
  world.SyncAtomBool(info.has_omega_k, root);
  if (world.rank() != root)
  {
    info.ncpu = ints[0];
    info.ndim = ints[1];
    info.levelmin = ints[2];
    info.levelmax = ints[3];
    info.boxlen = dbls[0];
    info.time = dbls[1];
    info.aexp = dbls[2];
    info.H0 = dbls[3];
    info.omega_m = dbls[4];
    info.omega_l = dbls[5];
    info.omega_k = dbls[6];
    info.omega_b = dbls[7];
    info.unit_l = dbls[8];
    info.unit_d = dbls[9];
    info.unit_t = dbls[10];
  }
}

} // namespace

bool CheckFloatPrecisionWarningNeeded(double box_size, int levelmax, double &ulp_center, double &finest_cell)
{
  finest_cell = box_size * std::ldexp(1.0, -levelmax);
#ifdef HBT_REAL8
  ulp_center = 0.0;
  return false;
#else
  float center = static_cast<float>(0.5 * box_size);
  float next = std::nextafter(center, std::numeric_limits<float>::infinity());
  ulp_center = static_cast<double>(next - center);
  return ulp_center > 0.1 * finest_cell;
#endif
}

void RamsesReader_t::LoadSnapshot(MpiWorker_t &world, int snapshotId, std::vector<Particle_t> &Particles,
                                  Cosmology_t &Cosmology)
{
  Particles.clear();

  const int root = 0;
  std::string dir_name, id_tag, snap_dir, info_path, desc_path;
  RamsesInfo_t info;
  DescriptorLayout_t layout;
  std::string root_error;

  if (world.rank() == root)
  {
    try
    {
      if (HBTConfig.BoxSize <= 0 || HBTConfig.SofteningHalo <= 0)
        throw std::runtime_error("BoxSize and SofteningHalo must be positive for SnapshotFormat ramses");
      if (HBTConfig.LengthInMpch <= 0 || HBTConfig.VelInKmS <= 0 || HBTConfig.MassInMsunh <= 0)
        throw std::runtime_error("LengthInMpch, VelInKmS and MassInMsunh must be positive for SnapshotFormat ramses");
#ifndef DM_ONLY
      if (!(HBTConfig.TracerParticleBitMask & (1 << TypeDM)))
        throw std::runtime_error("TracerParticleTypes must include dark matter (type 1) for SnapshotFormat ramses");
#endif

      ResolveSnapshotNames(snapshotId, dir_name, id_tag);
      snap_dir = HBTConfig.SnapshotPath + "/" + dir_name;
      info_path = snap_dir + "/info_" + id_tag + ".txt";
      desc_path = snap_dir + "/part_file_descriptor.txt";

      info = ReadInfoFile(snap_dir, info_path);
      layout = ReadPartDescriptor(desc_path);

      const double h = info.H0 / 100.0;
      const double box_mpch = info.boxlen * info.unit_l / info.aexp / RAMSES_MPC_CM * h;
      const double box_hbt = box_mpch / static_cast<double>(HBTConfig.LengthInMpch);
      const double cfg_box = static_cast<double>(HBTConfig.BoxSize);

      if (std::abs(box_hbt - cfg_box) > BOX_REL_TOL * cfg_box)
      {
        std::ostringstream oss;
        oss << std::setprecision(12) << "RAMSES box size mismatch in " << info_path << ": info file gives " << box_hbt
            << " (=" << box_mpch << " Mpc/h, LengthInMpch=" << HBTConfig.LengthInMpch << "), but config BoxSize is "
            << cfg_box;
        throw std::runtime_error(oss.str());
      }
    }
    catch (const std::exception &e)
    {
      root_error = e.what();
    }
  }

  ThrowIfAnyRankFailed(world, root_error);

  world.SyncContainer(snap_dir, MPI_CHAR, root);
  world.SyncContainer(id_tag, MPI_CHAR, root);
  SyncRamsesInfo(world, info, root);
  SyncDescriptorLayout(world, layout, root);

  /* Precision check on rank 0 (warning only, emitted at most once per run). */
  if (world.rank() == root)
  {
    double ulp_center = 0.0, finest_cell = 0.0;
    if (CheckFloatPrecisionWarningNeeded(static_cast<double>(HBTConfig.BoxSize), info.levelmax, ulp_center,
                                         finest_cell))
    {
      static bool precision_warned = false;
      if (!precision_warned)
      {
        precision_warned = true;
        std::cerr << "WARNING: HBTReal is 4-byte float and the float spacing at the box centre (" << ulp_center
                  << ") exceeds 0.1 of the finest RAMSES cell BoxSize/2^levelmax (" << finest_cell
                  << ", levelmax=" << info.levelmax << "). Rebuild with -DHBT_REAL8=ON for deep zoom runs."
                  << std::endl;
      }
    }
  }

  /* Ensure derived config constants and Cosmology.Hz are consistent with the
   * configured units and never stale from an earlier snapshot (Cosmology_t::Set
   * only recomputes Hz when Hz == -1.0).
   */
  HBTConfig.BoxHalf = HBTConfig.BoxSize / static_cast<HBTReal>(2.0);
  HBTConfig.TreeNodeResolution = HBTConfig.SofteningHalo * static_cast<HBTReal>(0.1);
  HBTConfig.TreeNodeResolutionHalf = HBTConfig.TreeNodeResolution / static_cast<HBTReal>(2.0);
  if (HBTConfig.ParticlesSplit < 0)
    HBTConfig.ParticlesSplit = 0;

  PhysicalConst::G =
    43.0071 * (HBTConfig.MassInMsunh / 1e10) / HBTConfig.VelInKmS / HBTConfig.VelInKmS / HBTConfig.LengthInMpch;
  PhysicalConst::H0 = 100. * (1. / HBTConfig.VelInKmS) / (1. / HBTConfig.LengthInMpch);

  Cosmology.Set_Hz(-1.0);
  Cosmology.Set(info.aexp, info.omega_m, info.omega_l);

  /* Unit conversions from RAMSES code units into HBT config units:
   *
   * Velocity derivation from RAMSES amr/units.f90 & pm/move_fine.f90:
   *   In cosmological RAMSES runs (cosmo=.true.), particle positions xp are
   *   comoving coordinates normalised to the box (boxlen = 1), advanced in
   *   superconformal time dtau = dt_proper / scale_t via xp <- xp + vp * dtau
   *   (pm/move_fine.f90:541), so code velocity is vp = dx_code / dtau.
   *   In amr/units.f90:20,24,27:
   *     scale_l = unit_l = a * boxlen_ini * Mpc2cm / h   (physical cm per code length)
   *     scale_t = unit_t = a^2 / (H0 * 1e5 / Mpc2cm)     (seconds per dtau)
   *     scale_v = scale_l / scale_t
   *   Multiplying vp by unit_l / unit_t gives:
   *     vp * (unit_l / unit_t) = (dx_code / dtau) * (a * L_comov_cm) / (dt_proper / dtau)
   *                            = a * (dx_comov_cm / dt_proper)
   *                            = v_peculiar_physical [cm/s].
   *   (Cross-check in amr/output_amr.f90:617,662 savegadget(): RAMSES converts vp
   *   to Gadget's u = v_pec / sqrt(a) via vp * (100 * boxlen_ini / a) / sqrt(a)
   *   = (vp * unit_l / unit_t / 1e5) / sqrt(a), confirming vp * unit_l / unit_t / 1e5
   *   is already the physical peculiar velocity in km/s, with NO extra a or sqrt(a).)
   *   In HBT, Snapshot_t::RelativeVelocity (src/snapshot.h:146) computes physical
   *   relative velocity as (targetVel - refVel) + Hz * ScaleFactor * dx_comov,
   *   adding the Hubble flow H(a) * a * dx_comov to PhysicalVelocity, so
   *   PhysicalVelocity must be the physical peculiar velocity in units of VelInKmS.
   */
  const double h = info.H0 / 100.0;
  const double length_scale_hbt =
    (info.unit_l / info.aexp / RAMSES_MPC_CM * h) / static_cast<double>(HBTConfig.LengthInMpch);
  const double vel_scale_hbt = (info.unit_l / info.unit_t / RAMSES_KM_CM) / static_cast<double>(HBTConfig.VelInKmS);
  const double mass_scale_hbt = (info.unit_d * info.unit_l * info.unit_l * info.unit_l / RAMSES_MSUN_G * h) /
                                static_cast<double>(HBTConfig.MassInMsunh);

  HBTInt file_begin = 0, file_end = 0;
  AssignTasks(world.rank(), world.size(), info.ncpu, file_begin, file_end);

  const int max_io = (HBTConfig.MaxConcurrentIO > 0) ? HBTConfig.MaxConcurrentIO : world.size();
  for (int batch_start = 0; batch_start < world.size(); batch_start += max_io)
  {
    std::string local_error;
    if (world.rank() >= batch_start && world.rank() < batch_start + max_io)
    {
      try
      {
        for (HBTInt f = file_begin; f < file_end; f++)
        {
          int icpu = static_cast<int>(f) + 1;
          std::string part_path = snap_dir + "/part_" + id_tag + ".out" + FormatFiveDigit(icpu);
          ReadPartFile(part_path, info, layout, length_scale_hbt, vel_scale_hbt, mass_scale_hbt, Particles);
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

} // namespace RamsesIO
