#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "config_parser.h"
#include "verify.h"

static void write_file(const std::string &path, const std::string &content)
{
  std::ofstream f(path, std::ios::out | std::ios::trunc);
  verify(f.is_open());
  f << content;
}

static std::string base_swift_config()
{
  return "SnapshotPath /tmp/snap\n"
         "HaloPath /tmp/halo\n"
         "SubhaloPath /tmp/sub\n"
         "SnapshotFileBase snap\n"
         "MaxSnapshotIndex 3\n"
         "BoxSize 100.0\n"
         "SofteningHalo 0.01\n"
         "SnapshotFormat swiftsim\n";
}

static void test_blank_optional_preserves_default()
{
  const std::string path = "test_config_blank_opt.conf";
  write_file(path, base_swift_config() + "ParticlesSplit\n");

  Parameter_t cfg;
  cfg.ParseConfigFile(path.c_str());
#ifndef DM_ONLY
  verify(cfg.ParticlesSplit == 1);
#else
  verify(cfg.ParticlesSplit == 0);
#endif
  std::remove(path.c_str());
}

static void test_malformed_value_throws()
{
  const std::string path = "test_config_malformed.conf";
  write_file(path, base_swift_config() + "ParticlesSplit -\n");

  Parameter_t cfg;
  bool threw = false;
  try
  {
    cfg.ParseConfigFile(path.c_str());
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw);
  std::remove(path.c_str());
}

static void test_invalid_tracer_type_and_reassign_throw()
{
  const std::string path1 = "test_config_bad_tracer.conf";
  write_file(path1, base_swift_config() + "TracerParticleTypes 99\n");

  Parameter_t cfg1;
  bool threw = false;
  try
  {
    cfg1.ParseConfigFile(path1.c_str());
  }
  catch (const std::invalid_argument &)
  {
    threw = true;
  }
  verify(threw);
  std::remove(path1.c_str());

  const std::string path2 = "test_config_bad_reassign.conf";
  write_file(path2, base_swift_config() + "ReassignParticles 1\nNumNeighboursForReassignment 0\n");

  Parameter_t cfg2;
  threw = false;
  try
  {
    cfg2.ParseConfigFile(path2.c_str());
  }
  catch (const std::invalid_argument &)
  {
    threw = true;
  }
  verify(threw);
  std::remove(path2.c_str());
}

static void test_parse_hbt_params_bounds()
{
  const std::string path = "test_config_bounds.conf";
  write_file(path, base_swift_config() + "SnapshotIdList 10 20 30 40\n");

  // Local config is distinct from global HBTConfig (which has empty SnapshotIdList)
  Parameter_t cfg;
  int start = -1, end = -1;
  char arg0[] = "HBT";
  char arg1[64];
  std::snprintf(arg1, sizeof(arg1), "%s", path.c_str());
  char arg2[] = "1";
  char arg3[] = "2";
  char *argv_ok[] = {arg0, arg1, arg2, arg3};
  ParseHBTParams(4, argv_ok, cfg, start, end);
  verify(start == 1 && end == 2);

  // Out-of-bounds snapshot_end should throw
  Parameter_t cfg_bad;
  char arg3_bad[] = "99";
  char *argv_bad[] = {arg0, arg1, arg2, arg3_bad};
  bool threw = false;
  try
  {
    ParseHBTParams(4, argv_bad, cfg_bad, start, end);
  }
  catch (const std::invalid_argument &)
  {
    threw = true;
  }
  verify(threw);
  std::remove(path.c_str());
}

static void test_verify_macro_dangling_else()
{
  bool else_ran = false;
  if (false)
    verify(false);
  else
    else_ran = true;
  verify(else_ran);
}

int main()
{
  test_blank_optional_preserves_default();
  test_malformed_value_throws();
  test_invalid_tracer_type_and_reassign_throw();
  test_parse_hbt_params_bounds();
  test_verify_macro_dangling_else();
  return 0;
}
