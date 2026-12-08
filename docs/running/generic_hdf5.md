# Snapshots in any HDF5 layout

With `SnapshotFormat generic_hdf5`, HBT-HERONS reads particle data from HDF5 files whose layout and units are described in the parameter file, so simulations from codes without a dedicated reader can be analysed without writing code. Combine it with any group format; [`membership_hdf5`](membership_groups.md) reads FoF groups from per-particle HDF5 files written by any FoF finder.

For each output, HBT-HERONS needs for every particle a persistent ID, a comoving position, a physical peculiar velocity and a mass (and, for gas in builds with thermal unbinding, an internal energy), plus the scale factor and the cosmology.

!!! note

    Particle IDs must be unique across all loaded particle types, and each particle must keep its ID from one output to the next. Codes that number particle types separately can be handled with `SnapshotTypeIdOffsets`. Gas on a grid (AMR cells) has no persistent IDs and cannot be tracked.

## Where the data are

| <div style="width:250px">Property</div> | <div style="width:170px">Default</div> | <div style="width:480px">Description</div> |
| :-- | :-- | :-- |
| `SnapshotFileNamePattern` | - (required) | File name of each output, relative to `SnapshotPath` unless it starts with `/`. Placeholders: `{snapshot}`, `{snapshot:N}` (zero-padded to `N` digits), `{name}` (entry of `snapshotlist.txt`) and `{file}` / `{file:N}` (file number; files 0, 1, ... are read until one is missing). |
| `SnapshotParticleTypes` | `1` | HBT particle types to load (0 gas, 1 dark matter, 4 stars, 5 black holes, ...). Dark-matter-only builds accept only `1`. |
| `SnapshotParticleGroups` | `PartType<t>` | HDF5 group holding each type, one per entry of `SnapshotParticleTypes`. A group missing from a file means that file holds no particles of that type. |
| `SnapshotIdDataset` | `ParticleIDs` | Particle ID dataset inside each group. Any integer type. |
| `SnapshotPositionDataset` | `Coordinates` | Positions, shape (N, 3). |
| `SnapshotVelocityDataset` | `Velocities` | Velocities, shape (N, 3). |
| `SnapshotMassDataset` | `Masses` | Masses, shape (N). Where this dataset does not exist, the type's entry of `SnapshotMassTableAttribute` is used. |
| `SnapshotMassTableAttribute` | - | Attribute holding one constant mass per particle type, indexed by the HBT type, for example `/Header@MassTable`. |
| `SnapshotInternalEnergyDataset` | `InternalEnergy` | Specific internal energy of gas, read for type 0 in builds with thermal unbinding. |
| `SnapshotTypeIdOffsets` | 0 | Number added to the IDs of each type, one per entry of `SnapshotParticleTypes`. |

## Header values

Each of these is either a number or an attribute written as `object@name` (for example `/Header@Time` or `Cosmology@Scale-factor`), read from the first file of the output.

| Property | Default | Description |
| :-- | :-- | :-- |
| `SnapshotScaleFactor` | `/Header@Time` | Scale factor *a*. |
| `SnapshotOmegaM0` | `/Header@Omega0` | Matter density parameter today. |
| `SnapshotOmegaLambda0` | `/Header@OmegaLambda` | Dark energy density parameter today. |
| `SnapshotHubbleParam` | `/Header@HubbleParam` | Dimensionless Hubble parameter *h*. Only read if a unit conversion below uses an *h* exponent. |
| `SnapshotBoxSize` | - | Box size in file units. If set, it is converted like a position and must agree with `BoxSize` to 0.01 per cent, which catches a wrong length conversion. |

## Units

HBT-HERONS works in the units set by `LengthInMpch`, `VelInKmS` and `MassInMsunh` (by default comoving Mpc/h, physical km/s and 10<sup>10</sup> M<sub>&#9737;</sub>/h). Each quantity Q (`Length`, `Velocity`, `Mass`, `InternalEnergy`) is converted from the value stored in the file as

$$
Q_{\rm HBT} = Q_{\rm file} \times \texttt{Snapshot<Q>Factor} \times a^{\texttt{Snapshot<Q>AExponent}} \times h^{\texttt{Snapshot<Q>HExponent}}
$$

with all factors 1 and all exponents 0 by default. Positions must end up comoving and velocities must end up as physical peculiar velocities; HBT-HERONS adds the Hubble flow itself. Positions are wrapped into the periodic box.

| Stored in the file | Settings |
| :-- | :-- |
| Positions in comoving kpc/h | `SnapshotLengthFactor 0.001` |
| Positions in comoving Mpc (no *h*) | `SnapshotLengthHExponent 1` |
| Positions in physical Mpc/h | `SnapshotLengthAExponent -1` |
| Gadget velocities *u* = *v*/&radic;*a* | `SnapshotVelocityAExponent 0.5` |
| Peculiar velocities in km/s | (defaults) |
| Masses in 10<sup>10</sup> M<sub>&#9737;</sub> (no *h*) | `SnapshotMassHExponent 1` |

## Examples

A Gadget or AREPO style output in kpc/h, split over several files, with a dark matter mass table:

```
SnapshotFormat             generic_hdf5
SnapshotFileNamePattern    snapdir_{snapshot:3}/snap_{snapshot:3}.{file}.hdf5
SnapshotParticleTypes      1 4
SnapshotMassTableAttribute /Header@MassTable
SnapshotBoxSize            /Header@BoxSize
SnapshotLengthFactor       0.001
SnapshotVelocityAExponent  0.5
```

A single-file output in h-free units, with header values in a `Cosmology` group and dark matter in a group called `DMParticles`:

```
SnapshotFormat           generic_hdf5
SnapshotFileNamePattern  output_{snapshot:4}.hdf5
SnapshotParticleGroups   DMParticles
SnapshotScaleFactor      Cosmology@Scale-factor
SnapshotOmegaM0          Cosmology@Omega_m
SnapshotOmegaLambda0     0.693
SnapshotHubbleParam      Cosmology@h
SnapshotLengthHExponent  1
SnapshotMassHExponent    1
```

`SnapshotFileBase` is not needed with this format. `BoxSize` and `SofteningHalo` are still required.

## How the files are read

The first MPI rank reads the header values from the first file and checks every dataset of every file (existence, shape, matching lengths, and a mass for every particle). The particles of all types in all files are then split evenly between ranks, which read their share in chunks (at most `MaxConcurrentIO` ranks read at the same time). A broken file or setting stops the run on every rank with a message naming the file, dataset or parameter.
