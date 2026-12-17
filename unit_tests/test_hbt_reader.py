import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from toolbox.HBTReader import HBTReader


class ReaderRegression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def sorted_reader(self, count):
        with h5py.File(self.path / "OrderedSubSnap_003.hdf5", "w") as f:
            f["NumberOfSubhalosInAllFiles"] = [count]
            f["Subhalos/TrackId"] = np.arange(count)
            f["Subhalos/ParticleOffset"] = np.arange(count)
            f["Subhalos/SnapshotOfBirth"] = np.full(count, 3, dtype=int)
            f["Particles/ParticleIDs"] = np.arange(count) + 100
        return HBTReader(str(self.path), sorted_catalogues=True)

    def test_empty_sorted_particles(self):
        ids = self.sorted_reader(0).LoadSubhaloParticleIDs()
        self.assertEqual(ids.shape, (0,))
        self.assertEqual(ids.dtype, object)

    def test_empty_raw_particles(self):
        (self.path / "003").mkdir()
        with h5py.File(self.path / "003/SubSnap_003.0.hdf5", "w") as f:
            f["NumberOfFiles"] = [1]
            f["Subhalos"] = np.empty(0, dtype=[("TrackId", "i8")])
        ids = HBTReader(str(self.path)).LoadSubhaloParticleIDs()
        self.assertEqual(ids.shape, (0,))
        self.assertEqual(ids.dtype, object)

    def test_negative_track_does_not_select_last_row(self):
        reader = self.sorted_reader(2)
        with self.assertRaises(ValueError):
            reader.LoadSubhaloProperties(TrackId=-1)

    def test_empty_selection(self):
        reader = self.sorted_reader(2)
        self.assertEqual(reader.LoadSubhaloProperties(TrackId=[]).size, 0)

    def test_snapshot_limit_between_outputs(self):
        reader = self.sorted_reader(1)
        track, = reader.LoadSubhaloEvolution(0, snap_max=4)
        np.testing.assert_array_equal(track["Snapshot"], [3])
