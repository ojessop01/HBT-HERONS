import tempfile
import unittest
from pathlib import Path

import h5py

from toolbox.catalogue_cleanup.check_sorted_output import check_output


class DarkMatterCatalogue(unittest.TestCase):
    def test_mass_check_without_type_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sorted.hdf5"
            with h5py.File(path, "w") as f:
                f["Subhalos/Nbound"] = [2]
                f["Subhalos/Mbound"] = [3.0]
                f["Subhalos/ParticleOffset"] = [0]
                f["Particles/Type"] = [1, 1]
                f["Particles/Masses"] = [1.0, 2.0]
            check_output(path)
            # Missing NboundType must not disable the independent mass check.
            with h5py.File(path, "r+") as f:
                f["Subhalos/Mbound"][0] = 4.0
            with self.assertRaises(AssertionError):
                check_output(path)
