#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "config_parser.h"
#include "verify.h"

static void write_cfg(const std::string &path, const std::string &extra)
{
  std::ofstream f(path, std::ios::out | std::ios::trunc);
  verify(f.is_open());
  f << "SnapshotPath /tmp/snap\nHaloPath /tmp/halo\nSubhaloPath /tmp/sub\n"
    << "SnapshotFileBase snap\nMaxSnapshotIndex 3\nBoxSize 100.0\n"
    << "SofteningHalo 0.01\nSnapshotFormat swiftsim\n"
    << extra;
}

int main()
{
  const std::string p1 = "test_config_blank_1.conf";
  write_cfg(p1, "ParticlesSplit\n");
  Parameter_t cfg1;
  cfg1.ParseConfigFile(p1.c_str());
  write_cfg(p1, "");
  Parameter_t omitted;
  omitted.ParseConfigFile(p1.c_str());
  verify(cfg1.ParticlesSplit == omitted.ParticlesSplit);
  std::remove(p1.c_str());

  const std::string p2 = "test_config_blank_2.conf";
  write_cfg(p2, "ParticlesSplit -\n");
  Parameter_t cfg2;
  bool threw = false;
  try
  {
    cfg2.ParseConfigFile(p2.c_str());
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw);
  std::remove(p2.c_str());
  return 0;
}
