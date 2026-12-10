# RAMSES simulations (dark-matter-only)

HBT-HERONS can read cosmological [RAMSES](https://github.com/ramses-organisation/ramses) particle outputs directly (`SnapshotFormat ramses`) and track subhaloes using **dark matter particles only** (`family == 1`). Because HBT-HERONS does not run a Friends-of-Friends (FoF) finder internally, you supply the FoF groups of each analysed output as HDF5 files (`GroupFileFormat membership_hdf5`, see [FoF groups](#fof-groups)).

An annotated example configuration file is provided in [`examples/configs/ramses/RAMSES.conf`](https://github.com/SWIFTSIM/HBT-HERONS/blob/master/examples/configs/ramses/RAMSES.conf).

!!! note

    Both the default build and `-DHBT_DM_ONLY=ON` builds are supported. Since only dark matter particles are loaded for RAMSES inputs, compiling with `-DHBT_DM_ONLY=ON` is recommended to reduce the per-particle memory footprint. If dark matter particle IDs can exceed $2^{31}-1$, keep `-DHBT_INT8=ON` (the default).

## Snapshot directory layout

Each analysed RAMSES output `NNNNN` (5-digit zero-padded output number) must reside under `SnapshotPath` with the standard RAMSES file layout:

```text
<SnapshotPath>/
└── output_NNNNN/
    ├── info_NNNNN.txt
    ├── part_file_descriptor.txt
    ├── part_NNNNN.out00001
    ├── part_NNNNN.out00002
    └── ... (up to ncpu)
```

* `SnapshotFileBase` and `SnapshotDirBase` are not used when `SnapshotFormat` is `ramses` and can be omitted.
* **Non-contiguous outputs**: if you only analyse a subset of RAMSES outputs (for example `output_00005`, `output_00012`, `output_00020`), list the output numbers in `SnapshotIdList` (e.g. `SnapshotIdList 5 12 20` with `MinSnapshotIndex 0` and `MaxSnapshotIndex 2`), or list `output_00005`, `output_00012`, ... one per line in `<SubhaloPath>/snapshotlist.txt`. The `{snapshot}` placeholder of `GroupFileNamePattern` is the RAMSES output number.
* **Descriptor requirement**: `part_file_descriptor.txt` (`# version: 1`) is mandatory. Column positions and numeric widths are taken from `part_file_descriptor.txt` rather than hard-coded indices, and must include `position_x`, `position_y`, `position_z`, `velocity_x`, `velocity_y`, `velocity_z`, `mass`, `identity` (32-bit `i` or 64-bit `q`), and `family` (signed 8-bit `b`). Extra columns (`potential`, `levelp`, `tag`, `metallicity`, `birth_time`, `partp`, etc.) are skipped automatically using their Fortran record sizes. Pre-2017 RAMSES outputs without `part_file_descriptor.txt` or without a `family` column are rejected with an error.
* **Cosmological runs only**: `info_NNNNN.txt` must come from a cosmological run (`cosmo = .true.`). Idealised / non-cosmological runs are rejected.

## Dark matter filtering and particle IDs

In RAMSES outputs, the header count `npart` in each `part_NNNNN.outCCCCC` file counts **all** particle families written to that file. HBT-HERONS streams the `family` column first and keeps **only `family == 1` (`FAM_DM`)** before any MPI exchange or ID hashing:

* **Star and tracer ID collisions**: RAMSES star particles (`family == 2`) use an independent ID counter starting at `1`, so star `identity` values collide directly with dark matter `identity` values. Tracer families (`family <= 0`, such as gas, DM, star, or sink tracers) and debris (`family == 4`, which may have negative IDs) are likewise discarded on read.
* **Unique, persistent DM IDs**: every dark matter particle (`family == 1`) must have a **non-negative (`>= 0`), globally unique `identity` that persists unchanged across all analysed snapshots**. Duplicate or non-persistent DM IDs will break particle matching and subhalo tracking.

## FoF groups

RAMSES does not write FoF groups, and HBT-HERONS does not compute them. Run a FoF finder on the dark matter of each output, write the result as one HDF5 file per output listing the particle ID and group ID of every grouped particle, and read it with `GroupFileFormat membership_hdf5`. The file and dataset names are set in the parameter file; see [FoF groups from per-particle HDF5 files](membership_groups.md) for all options.

The particle IDs must be the RAMSES `identity` values of dark matter particles (`family == 1`). Star and tracer IDs are not loaded, so a group file that lists them stops the run with an "is not among the particles loaded" error naming the ID.

For a zoom-in, link only the finest (high-resolution) dark matter and leave the heavier boundary particles out of the group files (see the zoom caveats below).

A file with the default dataset names:

```python
import h5py
import numpy as np

# dm_ids, fof_ids: 1D arrays for the grouped dark matter particles (family == 1)
with h5py.File("fof_00010.hdf5", "w") as f:
    f.create_dataset("ParticleIDs", data=np.asarray(dm_ids, dtype=np.int64))
    f.create_dataset("GroupIDs", data=np.asarray(fof_ids, dtype=np.int64))
    f.attrs["NullGroupID"] = np.int64(-1)
```

```text
GroupFileFormat      membership_hdf5
GroupFileNamePattern fof_{snapshot:5}.hdf5
```

The membership file written by the `swiftfof` FoF code, which reads RAMSES outputs directly (with `Ramses:zoom_split_dm: 1` it links only the finest dark matter), can be read as it is:

```text
GroupFileFormat         membership_hdf5
GroupFileNamePattern    sfof_{snapshot:5}_particles.hdf5
GroupParticleIdDatasets PartType1/ParticleIDs
GroupIdDatasets         PartType1/FOFGroupIDs
GroupNullIdAttribute    /Header@GroupIDDefault
```

`{snapshot:5}` is the RAMSES output number padded to five digits, as in `output_00010`. When `SnapshotIdList` is used, it is the listed output number.

## Units and conversions

HBT-HERONS keeps the internal and output unit system configured by `LengthInMpch` (default $1\,h^{-1}\,\mathrm{Mpc}$), `VelInKmS` (default $1\,\mathrm{km\,s^{-1}}$), and `MassInMsunh` (default $10^{10}\,h^{-1}\,\mathrm{M}_\odot$). Using `unit_l`, `unit_d`, `unit_t`, `aexp`, `H0`, and `boxlen` from `info_NNNNN.txt` with $h = H_0 / 100$, RAMSES code values are converted in double precision as:

$$
\begin{aligned}
x_{\mathrm{Mpc}/h} &= x_{\mathrm{code}} \, \frac{\mathrm{unit\_l}}{a_{\mathrm{exp}}\,\mathrm{Mpc\_cm}} \, h \quad &&\text{(comoving } h^{-1}\,\mathrm{Mpc}\text{)}, \\
L_{\mathrm{Mpc}/h} &= \mathrm{boxlen} \, \frac{\mathrm{unit\_l}}{a_{\mathrm{exp}}\,\mathrm{Mpc\_cm}} \, h \quad &&\text{(comoving } h^{-1}\,\mathrm{Mpc}\text{)}, \\
v_{\mathrm{km/s}} &= v_{\mathrm{code}} \, \frac{\mathrm{unit\_l}}{\mathrm{unit\_t} \times 10^5} \quad &&\text{(physical peculiar } \mathrm{km\,s^{-1}}\text{)}, \\
m_{\mathrm{M_\odot}/h} &= m_{\mathrm{code}} \, \frac{\mathrm{unit\_d}\,\mathrm{unit\_l}^3}{\mathrm{M_{\odot,g}}} \, h \quad &&\text{(} h^{-1}\,\mathrm{M}_\odot\text{)},
\end{aligned}
$$

and then divided by `LengthInMpch`, `VelInKmS`, and `MassInMsunh`, respectively.

* **Physical constants**: the reader uses RAMSES's exact `Mpc2cm = 3.0856776e24` cm and `M_sun = 1.9891000e33` g (`amr/constants.f90`) so that the comoving box size round-trips cleanly against `BoxSize` (checked to a relative tolerance of $10^{-4}$).
* **No Gadget $\sqrt{a}$ velocity factor**: in RAMSES (`amr/units.f90`, `pm/move_fine.f90`), normalised comoving coordinates are advanced in superconformal time $d\tau = dt_{\mathrm{proper}} / \mathrm{unit\_t}$, so $v_{\mathrm{code}} \cdot (\mathrm{unit\_l}/\mathrm{unit\_t})$ is already the physical peculiar velocity $a \dot{x}_{\mathrm{comov}}$ in $\mathrm{cm\,s^{-1}}$. No factor of $a$ or $\sqrt{a}$ is applied; `Snapshot_t::RelativeVelocity` adds the physical Hubble flow $H(z)\,a\,\Delta x_{\mathrm{comov}}$ during unbinding.
* **Periodic wrapping**: positions are converted and wrapped in `double`, cast to `HBTReal`, and wrapped again into $[0, \mathrm{BoxSize})$ so particles within half a floating-point ULP below the upper box face cannot round up to `BoxSize`.

## Choosing gravitational softening

RAMSES solves gravity on an adaptive mesh (Cloud-in-Cell PM/AMR) rather than with a Plummer spline softening, so `info_NNNNN.txt` contains no particle softening length. `SofteningHalo` therefore remains a **required** parameter in the HBT-HERONS configuration file (`MaxPhysicalSofteningHalo` is optional), and HBT-HERONS intentionally does not invent one from `levelmax`:

* In hydrodynamical and zoom-in runs, `levelmax` in `info_NNNNN.txt` frequently reflects gas/baryonic refinement several AMR levels finer than the dark matter mass resolution, or increases stepwise with scale factor to maintain a roughly constant physical resolution at low redshift.
* **Recommended choice**: set `SofteningHalo` (comoving, in units of `LengthInMpch`) to match the effective AMR force resolution of the dark matter component — typically comparable to one finest dark-matter cell width, $\Delta x_{\mathrm{comov}} \simeq \mathrm{BoxSize} / 2^{\ell_{\mathrm{DM,max}}}$ (or $\sim 0.5\text{--}1\,\Delta x_{\mathrm{min}}$ in uniform/DMO runs where $\ell_{\mathrm{DM,max}} = \mathrm{levelmax}$). If your RAMSES run uses quasi-Lagrangian refinement that caps the physical cell size at $\Delta x_{\mathrm{phys,min}}$ at late times, also set `MaxPhysicalSofteningHalo` to that physical floor (in units of `LengthInMpch`).

## Deep zoom-in simulations and `-DHBT_REAL8=ON`

By default, HBT-HERONS stores particle coordinates in 32-bit single precision (`HBT_REAL8=OFF`). At the centre of the simulation box ($0.5\,\mathrm{BoxSize}$), adjacent 32-bit `float` values are separated by $\approx 3 \times 10^{-8}\,\mathrm{BoxSize}$ (comparable to $\mathrm{BoxSize} / 2^{25}$).

In deep cosmological zoom-in simulations (roughly $\mathrm{levelmax} \ge 22$), single-precision coordinate rounding becomes comparable to or larger than a tenth of the finest AMR cell ($\mathrm{BoxSize} / 2^{\mathrm{levelmax}}$), degrading tree force accuracy and subhalo centre finding. When `HBT_REAL8` is `OFF` and the `float` ULP spacing at $0.5\,\mathrm{BoxSize}$ exceeds $0.1\,\mathrm{BoxSize} / 2^{\mathrm{levelmax}}$, MPI rank 0 emits a warning recommending that you recompile HBT-HERONS in double precision:

```bash
cmake -B build -DHBT_REAL8=ON -DHBT_DM_ONLY=ON
cmake --build build -j 8
```

## Hydrodynamical runs and zoom-in caveats

### Missing baryonic potential in hydrodynamical runs

When running on a hydrodynamical RAMSES simulation, HBT-HERONS loads **only the dark matter** (`family == 1`); gas on the AMR grid, stars, and sinks are ignored. Consequently:

* Gravitational unbinding omits the baryonic potential of gas and stars. Subhaloes with strongly baryon-dominated centres may appear slightly less tightly bound or disrupt slightly earlier than in a full-physics unbinding calculation, and reported bound masses (`Mbound`) reflect dark matter only.
* HBT-HERONS reads each particle's actual `mass` column and **does not** rescale dark matter masses by $\Omega_m / (\Omega_m - \Omega_b)$ (nor is there a configuration flag to do so). Whether to analyse unscaled DM masses or adjust masses when preparing inputs is a scientific modelling decision left to the user.

### Low-resolution (contaminating) particles and mixed masses in zooms

RAMSES zoom-in runs contain multiple dark matter particle masses (coarse boundary shells typically step up by factors of $8\times$ per AMR level, and even finest-level particles can vary slightly in mass depending on initial-condition generation). HBT-HERONS always reads per-particle masses rather than assuming equal-mass dark matter, but two zoom-specific effects require care:

1. **Contaminating boundary particles**: HBT-HERONS treats every `family == 1` particle identically as dark matter regardless of its mass or refinement level. If your FoF catalogue includes haloes near the boundary of the high-resolution zoom region that contain massive low-resolution DM particles, a handful of coarse particles can dominate the potential or seed artificial bound cores. Either restrict your FoF finder to high-resolution dark matter particles when making the group files (recommended when only uncontaminated zoom haloes are of interest; the coarse particles are then simply absent from the group files) or flag contaminated haloes in post-processing using their bound particle IDs/masses.
2. **Disable potential subsampling for strongly mixed masses**: by default (`MaxSampleSizeOfPotentialEstimate 1000`), HBT-HERONS estimates gravitational potentials in large subhaloes from a random subsample of 1000 particles. When a subhalo contains particles of strongly differing masses, random subsampling introduces large stochastic mass/potential noise. Set:
   ```text
   MaxSampleSizeOfPotentialEstimate 0
   ```
   in your parameter file to disable potential subsampling and evaluate exact tree potentials over all source particles.
