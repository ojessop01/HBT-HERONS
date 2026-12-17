#include <cstdio>
#include <stdexcept>
#include <string>

#include "hdf_wrapper.h"
#include "verify.h"

int main()
{
  const std::string path = "test_hdf5_attr_tmp.hdf5";
  hid_t f = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  verify(f >= 0);

  writeStringAttribute(f, "value_ok", "ExistingStr");
  std::string out = "initial";
  ReadAttribute(f, ".", "ExistingStr", out);
  verify(out == "value_ok");

  // Suppress expected HDF5 error messages
  H5E_auto2_t old_fn = nullptr;
  void *old_data = nullptr;
  H5Eget_auto2(H5E_DEFAULT, &old_fn, &old_data);
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

  // Reading a string attribute as an integer fails in H5Aread while H5Aclose succeeds
  int intval = 0;
  bool threw = false;
  try
  {
    ReadAttribute(f, ".", "ExistingStr", H5T_NATIVE_INT, &intval);
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw);

  // Reading a missing string attribute should throw and leave output unchanged
  out = "unchanged";
  threw = false;
  try
  {
    ReadAttribute(f, ".", "MissingStr", out);
  }
  catch (const std::runtime_error &)
  {
    threw = true;
  }
  verify(threw && out == "unchanged");

  H5Eset_auto2(H5E_DEFAULT, old_fn, old_data);
  H5Fclose(f);
  std::remove(path.c_str());
  return 0;
}
