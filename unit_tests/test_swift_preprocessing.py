import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from toolbox.swiftsim.particle_splitting.generate_splitting_information import (
    load_hbt_config,
    load_snapshot,
)


class SwiftPreprocessing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def config(self, text):
        path = self.path / "test.conf"
        path.write_text(text)
        return load_hbt_config(path)

    def test_nonzero_start_preserves_snapshot_numbers(self):
        config = self.config("MinSnapshotIndex 2\nMaxSnapshotIndex 4\n")
        self.assertEqual(config["SnapshotIdList"][2], 2)

    def test_default_minimum(self):
        config = self.config("MaxSnapshotIndex 2\n")
        self.assertEqual(config["MinSnapshotIndex"], 0)

    def test_inline_comments(self):
        config = self.config("MinSnapshotIndex 0\nMaxSnapshotIndex 2 # last\nSnapshotIdList 7 8 9 [IDs]\n")
        np.testing.assert_array_equal(config["SnapshotIdList"], [7, 8, 9])

    def test_stars_only_in_second_file(self):
        pattern = str(self.path / "snap.{file_nr}.hdf5")
        for i in range(2):
            with h5py.File(pattern.format(file_nr=i), "w") as f:
                f.create_group("Header").attrs["NumFilesPerSnapshot"] = [2]
                if i == 1:
                    f["PartType4/SplitCounts"] = [0, 1]
                    f["PartType4/SplitTrees"] = [0, 3]
                    f["PartType4/ParticleIDs"] = [30, 42]
                    f["PartType4/ProgenitorParticleIDs"] = [30, 21]
        data = load_snapshot(pattern)
        np.testing.assert_array_equal(data["particle_ids"], [42])
        np.testing.assert_array_equal(data["progenitor_ids"], [21])
