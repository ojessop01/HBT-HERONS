#include <cstring>

#include "hdf_wrapper.h"

void writeHDFmatrix(hid_t file, const void *buf, const char *name, hsize_t ndim, const hsize_t *dims, hid_t dtype,
                    hid_t dtype_file)
{
  hid_t dataspace = H5Screate_simple(ndim, dims, NULL);
  hid_t dataset = H5Dcreate2(file, name, dtype_file, dataspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (!(NULL == buf || 0 == dims[0]))
  {
    herr_t status = H5Dwrite(dataset, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);
    if (status < 0)
    {
      const int bufsize = 1024;
      char grpname[bufsize], filename[bufsize];
      H5Iget_name(file, grpname, bufsize);
      H5Fget_name(file, filename, bufsize);

      throw std::runtime_error("#### ERROR WRITING DATASET " + std::string(grpname) + "/" + std::string(name) +
                               " into " + std::string(filename) + ", error number " + std::to_string(status));
    }
  }
  H5Dclose(dataset);
  H5Sclose(dataspace);
}

/* Writes a string attribute in the specified file handle (e.g group, dataset, etc)*/
void writeStringAttribute(hid_t handle, const char *buf, const char *attr_name)
{
  if (H5Aexists(handle, attr_name))
    H5Adelete(handle, attr_name);

  hid_t atype = H5Tcopy(H5T_C_S1);
  if (atype < 0 || H5Tset_size(atype, *buf ? strlen(buf) : 1) < 0)
  {
    if (atype >= 0)
      H5Tclose(atype);
    throw std::runtime_error("Cannot create string datatype for " + std::string(attr_name));
  }

  hid_t hdf5_dataspace = H5Screate(H5S_SCALAR);
  hid_t hdf5_attribute = H5Acreate(handle, attr_name, atype, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);

  herr_t status = H5Awrite(hdf5_attribute, atype, buf);

  // Preserve any H5Awrite error across handle closes, and close the copied datatype handle.
  herr_t close_attr = H5Aclose(hdf5_attribute);
  herr_t close_space = H5Sclose(hdf5_dataspace);
  herr_t close_type = H5Tclose(atype);
  if (status >= 0 && close_type < 0)
    status = close_type;
  if (status >= 0 && close_attr < 0)
    status = close_attr;
  if (status >= 0 && close_space < 0)
    status = close_space;

  if (status < 0)
  {
    const int bufsize = 1024;
    char grpname[bufsize] = "", filename[bufsize] = "";
    H5Iget_name(handle, grpname, bufsize);
    H5Fget_name(handle, filename, bufsize);
    throw std::runtime_error("#### ERROR WRITING ATTRIBUTE " + std::string(grpname) + "/" + std::string(attr_name) +
                             " into " + std::string(filename) + ", error number " + std::to_string(status));
  }
}
