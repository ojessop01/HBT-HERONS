# FoF groups from per-particle HDF5 files

HBT-HERONS does not run a Friends-of-Friends (FoF) finder itself: it reads the FoF group of every particle from files written by another code. With `GroupFileFormat membership_hdf5`, these can be any HDF5 files that list, for each particle in a group, its particle ID and the ID of its group, as two 1D integer datasets of the same length. The names of the files, datasets and attributes are set in the parameter file, so the output of most FoF codes can be read as it is, without conversion.

This group format works with any `SnapshotFormat`, as long as the particle IDs in the group files are the IDs of particles HBT-HERONS loads from the snapshots.

## Parameters

| <div style="width:220px">Property</div> | <div style="width:150px">Default</div> | <div style="width:500px">Description</div> |
| :-- | :-- | :-- |
| `GroupFileFormat` | - | Set to `membership_hdf5`. |
| `GroupFileNamePattern` | - (required) | File name of the group file of each snapshot, relative to `HaloPath` unless it starts with `/`. See [file names](#file-names). |
| `GroupParticleIdDatasets` | `ParticleIDs` | Space-separated list of the datasets holding particle IDs, for example one per particle type. |
| `GroupIdDatasets` | `GroupIDs` | Space-separated list of the datasets holding the group ID of each row, in the same order as `GroupParticleIdDatasets`. |
| `GroupNullIdAttribute` | `NullGroupID` | Attribute holding the group ID that means "in no group", written as `object@name` (for example `/Header@GroupIDDefault`); a name without `@` is an attribute of the file root. Set to `none` to always use `GroupNullId`. |
| `GroupNullId` | -1 | Group ID that means "in no group", used when the attribute above does not exist. |

When `GroupNullIdAttribute` is left at its default, a file without that attribute silently uses `GroupNullId`. When you set `GroupNullIdAttribute` to anything else, the attribute must exist in every file, and HBT-HERONS stops with an error if it does not. This catches a mistyped attribute name, which would otherwise turn every ungrouped particle into one very large group.

## File names

`GroupFileNamePattern` can contain these placeholders:

| Placeholder | Replaced by |
| :-- | :-- |
| `{snapshot}` | The snapshot number (the `SnapshotIdList` entry, or the snapshot index). |
| `{snapshot:N}` | The snapshot number padded with zeros to `N` digits. |
| `{name}` | The entry of `snapshotlist.txt` for this snapshot. |
| `{file}`, `{file:N}` | The file number, for catalogues split over several files. Files 0, 1, 2, ... are read until one does not exist. |

For example, `groups_{snapshot:3}/fof_{snapshot:3}.{file}.hdf5` reads `groups_012/fof_012.0.hdf5`, `groups_012/fof_012.1.hdf5`, ... for snapshot 12.

## What the files must contain

* Each pair of datasets (`GroupParticleIdDatasets[i]`, `GroupIdDatasets[i]`) holds 1D integer arrays of equal length. Signed and unsigned 32- and 64-bit integers are accepted.
* Rows may be in any order. Particles in no group may be left out, or listed with the "no group" value.
* Group IDs other than the "no group" value must be 0 or larger. They do not need to be contiguous.
* A file with empty datasets is accepted, for example for early snapshots before any group has formed.

HBT-HERONS stops with an error naming the file and the particle ID if a particle ID appears twice, or is not one of the particles loaded from the snapshot (for example, star particles listed in the group file of a dark-matter-only run).

## Examples

A single file per snapshot with the default dataset names:

```
GroupFileFormat      membership_hdf5
GroupFileNamePattern fof_{snapshot:5}.hdf5
```

The membership file written by `swiftfof` for dark matter:

```
GroupFileFormat         membership_hdf5
GroupFileNamePattern    sfof_{snapshot:5}_particles.hdf5
GroupParticleIdDatasets PartType1/ParticleIDs
GroupIdDatasets         PartType1/FOFGroupIDs
GroupNullIdAttribute    /Header@GroupIDDefault
```

Groups of several particle types, in a catalogue split over several files:

```
GroupFileFormat         membership_hdf5
GroupFileNamePattern    groups_{snapshot:3}/fof_{snapshot:3}.{file}.hdf5
GroupParticleIdDatasets PartType0/ParticleIDs PartType1/ParticleIDs PartType4/ParticleIDs
GroupIdDatasets         PartType0/FOFGroupIDs PartType1/FOFGroupIDs PartType4/FOFGroupIDs
GroupNullId             2147483647
```

## How the files are read

The rows of all dataset pairs of all files are treated as one list, which is split evenly between MPI ranks (at most `MaxConcurrentIO` ranks read at the same time). Each row is then sent to the rank that holds that particle, which checks the ID and attaches the particle to its group. Parts of a group found on different ranks are finally gathered onto one rank. The groups HBT-HERONS builds therefore do not depend on the row order in the files or on the number of MPI ranks.
