# OPM Utility Scripts

Utilities for FieldLine OPM-MEG data processing, including HPI coregistration,
quality checks, visualization, and channel tools.

## Install

```bash
pip install .

# Include helmet visualization tools that need pandas
pip install ".[tools]"

# Include the 3-D VTK visualiser (also needs pandas, PyQt5, vtk)
pip install ".[vtk]"

# Include the documentation builder
pip install ".[docs]"
```

Python 3.10 or newer is required. After installation the `opmutil` executable
is available on `PATH`. The [documentation overview](docs/index.md) links to
dedicated [Channels](docs/channels.md), [Tools](docs/tools.md), and
[HPI](docs/hpi/hpi.md) guides. Build them with `zensical build --strict`
or preview with `zensical serve` from the repository root after installing `.[docs]`.

For local development without installation, use `run_hpi.py` with the same
grouped arguments (see [Source-tree launcher](#source-tree-launcher)).

## Package layout

```
opm_utility_scripts/
├── __init__.py                       Public API
├── cli.py                            opmutil console-script entry point
├── channels/
│   ├── __init__.py                   Public channel helper exports
│   ├── core.py                       Channel utility functions
│   ├── triggers.py                   Split packed trigger channels
│   └── analog/
│       ├── __init__.py
│       ├── mapping.py                Generate analog channel mapping
│       ├── rename.py                 Rename analog channels in FIF files
│       └── analog_channel_mapping.json  Bundled default mapping
├── viz.py                            Visualisation utilities
├── io.py                             File I/O and dialog helpers
├── hpi/
│   ├── __init__.py
│   ├── _core.py                      Shared HPI pipeline (fit_hpi, fit_hpi_amplitudes,
│   │                                 apply_transform, save_raw, compute_fit_diagnostics)
│   ├── _options.py                   Shared HPI CLI arguments and defaults
│   ├── coregister.py                 Unified single/multi-file entry point
│   ├── check.py                      Dipole-fit HPI quality check
│   └── plot_hpi.py                   Check newest files matching globs
├── tools/
│   ├── __init__.py
│   ├── check_events.py               Inspect trigger events in FIF files
│   ├── helmetscan_2d.py              2-D helmet scan layout plot
│   ├── helmetscan_3d_vtk.py          3-D VTK helmet scan visualisation (requires vtk, PyQt5)
│   ├── hedscan_layout.mat            HEDscan layout file
│   ├── fieldlinebeta2bz_helmet.mat    Fieldline helmet layout file
│   └── data_sensors.csv              Sensor slot template for 3-D visualisation
└── run_hpi.py                        Supported source-tree launcher
```

## opmutil CLI

`opmutil` groups HPI operations under `hpi` and channel operations under
`channel`. Other tools remain available through their module entry points.

```
opmutil hpi coregister [arguments]
opmutil hpi check [arguments]
opmutil hpi plot-hpi [arguments]
opmutil channel split-triggers INPUT [-o OUTPUT] [-t CHANNEL]
opmutil channel analog-rename [--file FILE] [--newfile FILE] [--map JSON]
opmutil channel analog-mapping [--output FILE]
```

Use `opmutil --help`, `opmutil hpi --help`, or `opmutil channel --help` to
list operations; append `--help` to an operation for its arguments.
`opmutil --version` remains supported. Missing/unknown groups or operations
fail before any data is read or written.

### Clean-break migration

Old analog/trigger module paths are removed, without compatibility wrappers.
Old flat HPI commands fail with a migration message rather than forwarding to
the grouped commands. Update scripts and imports as follows:

| Former path or command (unsupported) | Current replacement |
|------------------------------------|---------------------|
| `opmutil coregister` | `opmutil hpi coregister` |
| `opmutil check` | `opmutil hpi check` |
| `opmutil plot-hpi` | `opmutil hpi plot-hpi` |
| `python run_hpi.py coregister` / `check` / `plot-hpi` | `python run_hpi.py hpi coregister` / `check` / `plot-hpi` |
| `opm_utility_scripts.analog` | `opm_utility_scripts.channels.analog` |
| `opm_utility_scripts.analog.mapping` | `opm_utility_scripts.channels.analog.mapping` |
| `opm_utility_scripts.analog.rename` | `opm_utility_scripts.channels.analog.rename` |
| `opm_utility_scripts.triggers` / direct `triggers.py` execution | `python -m opm_utility_scripts.channels.triggers` or `opmutil channel split-triggers` |
| `channels.py` implementation | `channels/core.py`; public imports from `opm_utility_scripts.channels` are unchanged |
| Mapping module writing its bundled JSON by default | Add `--output FILE` to write a caller-selected file; without it, no file is written |

Existing top-level function exports and HPI `python -m` entry points remain
supported. Do not execute relocated package files directly; use `python -m`,
the console script, or the source-tree launcher.

### `opmutil hpi coregister`

Select one or more data files; the transform is fitted once and applied to all
selected files. Output suffix: `_proc-hpi_raw.fif`, or
`_proc-hpi+ds_raw.fif` when resampling changes the sampling frequency.

Omitted required file inputs are requested through command-line prompts, so the
command works non-interactively, interactively, or anywhere in between.

```bash
# Fully interactive (command-line prompts)
opmutil hpi coregister

# Fully non-interactive
opmutil hpi coregister \
    --data AudOdd_raw.fif RSEO_raw.fif \
    --hpi  HPIBefore_raw.fif \
    --pol  digitisation.json \
    --freq 33 --sfreq 1000 \
    --save --overwrite --plot

# With noise-reference bad-channel detection and a custom GOF threshold
opmutil hpi coregister \
    --data AudOdd_raw.fif \
    --hpi  HPIBefore_raw.fif \
    --pol  digitisation.json \
    --reffile RestingState_raw.fif \
    --freq 33 --sfreq 1000 --gof 0.9 \
    --save

# Uncentred matching only (not the complete historical legacy engine)
opmutil hpi coregister \
    --data AudOdd_raw.fif \
    --hpi  HPIBefore_raw.fif \
    --pol  digitisation.json \
    --no-center-matching \
    --save

# Explicitly select the default (no rigid-refinement optimization)
opmutil hpi coregister \
    --data AudOdd_raw.fif \
    --hpi  HPIBefore_raw.fif \
    --pol  digitisation.json \
    --optimization none \
    --save
```

| Flag | Description | Default |
|------|-------------|---------|
| `--data` | One or more data files to apply the transform to | *(ask)* |
| `--hpi` | Raw HPI recording | *(ask)* |
| `--pol` | Polhemus digitisation file (`.json` or `.fif`) | *(ask)* |
| `--reffile` | Optional reference recording (e.g. resting state) used for background-power-based noisy channel detection | none; default noise policy tries a clean HPI tail |
| `--freq` | HPI drive frequency in Hz | `33` |
| `--gof` | Minimum dipole GOF for a coil to be included in the device-to-head transform fit | `0.95` |
| `--no-center-matching` | Compatibility alias for `--matching-strategy coordinate_nearest`; changes matching only, independently of refinement | centred |
| `--optimization` | Post-registration refinement: `none` or `rigid_gof` (bounded L-BFGS-B maximizing field-fit GOF); `rigid` is an alias for `rigid_gof` | `none` |
| `--sfreq` | Target sampling frequency in Hz | `1000` |
| `--save` / `--overwrite` / `--plot` | Save FIF outputs, overwrite existing FIF files, show and save an alignment PNG | off |

The following behavior controls are shared by `coregister` and `check`:

| Flag | Description | Default |
|------|-------------|---------|
| `--bad-channel-policy {auto,reference,none}` | `auto`: use the reference or a clean final five-second HPI tail, warning and skipping detection if unavailable; `reference`: require `--reffile`; `none`: skip noise detection. Explicit bads and invalid geometry are still excluded | `auto` |
| `--activation-window-s` | Actual amplitude-fit duration in seconds, centred on the detected activation midpoint; insufficient activation or out-of-bounds windows raise an error | `2.0` |
| `--localization-grid {coarse,medium,fine,mne_stock}` | OPM initial-guess grid: `coarse` 10 mm spacing / 5 mm clearance, `medium` 5 / 2 mm, `fine` 2 / 1 mm. `mne_stock` reproduces MNE 1.12.1 guess construction, not a different localizer (see below) | `fine` |
| `--gof-comparison {inclusive,strict}` | Include coils with GOF `>= --gof` or `> --gof`, respectively | `inclusive` |
| `--matching-strategy {centroid_nearest,coordinate_nearest}` | Nearest-target matching after centring each point cloud, or on raw coordinates; mutually exclusive with `--no-center-matching` | `centroid_nearest` |
| `--allow-repeated-matches` | Permit repeated nearest targets; degenerate rigid fits still raise an error | off (unique targets required) |
| `--settings-json [DIR]` | `coregister` writes one sidecar per saved data output beside that output by default; this option is only needed to choose an optional existing sidecar directory. `check` writes its fit-stage record only when requested | enabled for `coregister`; disabled for `check` |

The `coarse`, `medium`, and `fine` grids build a sphere at the maximum sensor
integration-point radius, then clip each guess to the origin-based radius of
its nearest sensor integration point (by Euclidean distance). `mne_stock`
instead builds its sphere at the **minimum** integration-point
radius, with **10 mm spacing**, **5 mm clearance**, and **zero exclusion**, exactly
as in MNE 1.12.1 `compute_chpi_locs`. Thus `coarse` and `mne_stock` are not generally
equivalent. Only the guesses change; the OPM localizer and refinement defaults
remain unchanged.

Centring removes bulk translation offsets, not arbitrary inter-frame rotations.
Matching and refinement are independent controls. There is no branch-selector
option: the historical approach names below are comparisons, not CLI presets.

Rigid-GOF refinement requires **at least four coils passing the GOF inclusion
threshold**. With three accepted coils, the geometric rigid registration is
retained without additional refinement. The effective method and any skip
reason are recorded in the fit settings and sidecar.

Polhemus-position GOFs use the same amplitude projector, sensor order and
whitening as free-position coil localization. Field GOF and geometric residuals
measure different agreement: a small residual does not guarantee a high field
GOF, and low field GOF alone does not prove faulty Polhemus digitisation.
Field-only disagreement is reported as **CHECK REGISTRATION**, with checks of
sensor geometry/calibration, correspondence, noise and movement rather than an
automatic redigitisation recommendation. Registration acceptance requires at
least three of the same coils to pass both residual and field-GOF thresholds;
missing or non-finite assessments are not counted as passes.
This three-coil acceptance rule is separate from the four-coil refinement rule.

### Settings sidecars

With `opmutil hpi coregister --save`, a settings sidecar is written **per
individual transformed data output** by default, next to that output, not once per HPI
recording or batch. Its name is
`hpi_<output-basename-with-.fif-replaced-by-.json>`. For example:

| Transformed output | Settings sidecar in the same directory |
|--------------------|------------------------------------------------|
| `subject_proc-hpi_raw.fif` | `hpi_subject_proc-hpi_raw.json` |
| `subject_proc-hpi+ds_raw.fif` | `hpi_subject_proc-hpi+ds_raw.json` |

```bash
opmutil hpi coregister \
    --data subject_raw.fif resting_raw.fif \
    --hpi HPIBefore_raw.fif --pol digitisation.json \
    --freq 33 --sfreq 1000 --save
```

Each output has its own sidecar even though both share the fitted transform.
An optional `--settings-json /existing/sidecar-directory` changes the sidecar
directory, not the per-output naming convention. Sidecars record input/output
basenames, library versions, effective fit settings, a compact results summary,
and `fit_results`: the device-to-head transform (translation in metres),
optimizer method/status, and one entry per HPI coil with its dipole GOF and
inclusion decision. Included coils also record their matched Polhemus point
(zero-based index), post-fit residual in metres, and Polhemus-position GOF.
Non-finite diagnostic values are represented as JSON `null`. Sidecars are
provenance records, not JSON configuration files read by the CLI.

For the API, fit once and write a sidecar after saving **each** output:

```python
from pathlib import Path
import mne
from opm_utility_scripts.hpi import fit_hpi, apply_transform, save_raw
from opm_utility_scripts.hpi._core import write_settings_json

hpifile, polfile = "HPIBefore_raw.fif", "digitisation.json"
fit = fit_hpi(hpifile, polfile, 33, optim="none", localization_grid="fine")
target_sfreq = 1000
for datafile in ("subject_raw.fif", "resting_raw.fif"):
    source_sfreq = mne.io.read_info(datafile, verbose="error")["sfreq"]
    suffix = "_proc-hpi"
    if int(target_sfreq) != int(source_sfreq):
        suffix += "+ds"
    raw = apply_transform(datafile, fit, new_sfreq=target_sfreq)
    output = Path(save_raw(raw, datafile, suffix + "_raw.fif", overwrite=True))
    sidecar = output.with_name("hpi_" + output.with_suffix(".json").name)
    write_settings_json(
        sidecar, fit, hpifile=hpifile, polfile=polfile,
        datafile=datafile, output_file=output,
    )
```

The lower-level `fit_hpi(..., settings_json="fit.json")` and
`fit_hpi_amplitudes(..., settings_json="amplitudes.json")` instead write an
explicit fit-stage record: they do not apply or save data outputs. Use the
per-output loop above for transformed-data provenance. `check` also has no
transformed data outputs; its settings record describes the check/fit stage.

### Version-specific command examples

The following commands show current CLI settings corresponding as closely as
possible to each historical release. They are **not version selectors** and do
not reproduce every historical implementation detail; all use the current
sequential fitter. Replace paths and frequency with values for your recording.

**v0.3.0**:

```bash
opmutil hpi coregister \
    --data subject_raw.fif \
    --hpi HPIBefore_raw.fif --pol digitisation.json \
    --freq 33 --bad-channel-policy auto \
    --activation-window-s 2 --gof 0.95 --gof-comparison inclusive \
    --matching-strategy centroid_nearest \
    --optimization rigid_gof --save
```

This explicitly enables bounded field-GOF refinement; the current CLI default
is `none`. It retains consistent OPM magnetometer ordering and unique matches.
When saving transformed FIFs,
coregister writes a provenance sidecar for each output by default; use
`--settings-json /existing/sidecar-directory` to change the sidecar directory.

**v0.2.0**:

```bash
opmutil hpi coregister \
    --data subject_raw.fif \
    --hpi HPIBefore_raw.fif --pol digitisation.json \
    --freq 33 --bad-channel-policy auto \
    --activation-window-s 2 --gof 0.95 --gof-comparison inclusive \
    --matching-strategy centroid_nearest --allow-repeated-matches \
    --optimization rigid_gof --save
```

The historical v0.2.0 implementation used noise exclusions after amplitude
fitting, a six-second crop whose first two seconds were fitted, and asymmetric
optimizer bounds. Those details cannot be selected by the current CLI; this
command is only the closest available mapping.

**v0.1.0**:

```bash
opmutil hpi coregister \
    --data subject_raw.fif \
    --hpi HPIBefore_raw.fif --pol digitisation.json \
    --freq 33 --bad-channel-policy none \
    --activation-window-s 2 --gof 0.9 --gof-comparison strict \
    --matching-strategy coordinate_nearest --allow-repeated-matches \
    --optimization none --save
```

This does not select the historical duplicate-frequency amplitude model,
integer-frequency peak spacing, or legacy input parsing. The current sequential
fitter and its non-degeneracy checks remain in effect. To test whether the
localization search grid explains a result difference, add
`--localization-grid mne_stock`; this selects the stock-MNE initial-guess grid
without changing the rest of the current pipeline.

For `coregister` and `check`, `--localization-grid` defaults to `fine`
(2 mm grid and 1 mm clearance). The `plot-hpi` wrapper defaults to `medium`.

### `opmutil hpi check`

Checks an HPI recording by fitting magnetic dipoles to the detected coil
fields.  Four modes depending on which arguments are supplied:

| Arguments | Mode |
|-----------|------|
| `--hpi` only | HPI-only — GOF + device-frame coil positions |
| `--pol` only | Polhemus-only — dig point summary + head-frame distances |
| `--hpi` + `--pol` | Full coregistration — GOF, residuals, recommendations |
| neither | Interactive command-line prompts for both files |

```bash
# HPI-only (no polhemus required)
opmutil hpi check --hpi HPIbefore_raw.fif

# Full coregistration
opmutil hpi check --hpi HPIbefore_raw.fif --pol digitisation.json

# Override drive frequency and GOF threshold; verbose output
opmutil hpi check --hpi HPIbefore_raw.fif --pol digitisation.json \
    --freq 33 --gof 0.95 --detailed

# With noise-reference bad-channel detection and rigid-refinement optimization
opmutil hpi check --hpi HPIbefore_raw.fif --pol digitisation.json \
    --reffile RestingState_raw.fif --optimization rigid

# Uncentred matching only (not the complete historical legacy engine)
opmutil hpi check --hpi HPIbefore_raw.fif --pol digitisation.json \
    --no-center-matching
```

| Flag | Description | Default |
|------|-------------|---------|
| `--hpi` | Path to the raw HPI `.fif` file | *(ask)* |
| `--pol` | Path to Polhemus file (`.fif` or `.json`) | *(ask)* |
| `--freq` | HPI drive frequency in Hz | `33` |
| `--reffile` | Optional reference recording used for background-power-based noisy channel detection | none; default noise policy tries a clean HPI tail |
| `--gof` | Minimum dipole GOF for a coil to be included in the device-to-head transform fit | `0.95` |
| `--detailed` | Show full diagnostics in `--hpi` + `--pol` mode | off |
| `--optimization` | `none` or `rigid_gof`; `rigid` is a compatibility alias. Applies in full coregistration mode | `none` |
| `--no-center-matching` | Alias for `--matching-strategy coordinate_nearest`, independent of refinement; applies in full coregistration mode | centred |

See the shared behavior controls above for noise policy, sensor population,
activation window, GOF comparison, matching and settings output.

### `opmutil hpi plot-hpi`

Selects the newest matching Polhemus file and tries HPI files newest first,
skipping files without active HPI outputs or detectable drive peaks, then
passes selected paths to `check`. Matching is case-insensitive and excludes
processed filenames containing `-proc` or `_proc` entities. File creation time
is used where available, with modification time as a fallback. Omit
`--pol-glob` for HPI-only plotting. Options supported
by `check` (such as `--detailed`) can be appended. This wrapper uses the
default drive frequency and rejects `--freq`; use `opmutil hpi check` or
`opmutil hpi coregister` to select a custom frequency. Its localization grid
defaults to `medium`, unlike the `fine` default of `check` and `coregister`;
add `--localization-grid fine` to use the same grid. Its bad-channel policy
defaults to `none`; add `--bad-channel-policy auto` to match the shared CLI.

```bash
opmutil hpi plot-hpi \
    --hpi-glob '/data/sub-01/**/HPI*raw.fif' \
    --pol-glob '/data/sub-01/**/digitisation*.json' \
    --detailed
```

### Channel operations and overwrite behavior

```bash
# Split di1 into four 8-bit STIM channels (trig0 through trig3)
opmutil channel split-triggers my_raw.fif
opmutil channel split-triggers my_raw.fif -o my_split_raw.fif -t di38

# Generate a caller-owned mapping, then use it for analog renaming
opmutil channel analog-mapping --output my_mapping.json
opmutil channel analog-rename --file my_raw.fif \
    --newfile my_renamed_raw.fif --map my_mapping.json
```

**Mapping generation writes only when `--output FILE` is supplied.** Without it,
`main([])` returns the mapping dictionary and the CLI exits without writing or
printing it. It never writes to the bundled
`channels/analog/analog_channel_mapping.json`. An existing output JSON is
overwritten; invalid destinations produce an error. Without `--map`, analog
renaming uses the bundled default independently of the working directory.

**FIF overwrite defaults are unchanged:**

- `split-triggers` keeps the original channels and adds `trig0` through `trig3`.
  Without `-o`, `my_raw.fif` becomes `my_trig_raw.fif`; other names use
  `<stem>_trig.fif`. Existing destination files are overwritten, including an
  explicitly selected input path.
- `analog-rename` **overwrites the input FIF when `--newfile` is omitted**.
  An explicit `--newfile` also overwrites an existing destination. Choose a
  separate output path to preserve the input recording.
- HPI coregistration saves only with `--save` and overwrites existing FIF outputs
  only with `--overwrite`; those flags default to off.

## Submodules (python -m)

Supported module entry points include:

```bash
# HPI coregistration
python -m opm_utility_scripts.hpi.coregister

# HPI quality check
python -m opm_utility_scripts.hpi.check --hpi HPIbefore_raw.fif

# Plot HPI checks for the newest matching file
python -m opm_utility_scripts.hpi.plot_hpi --hpi-glob '/data/**/HPI*raw.fif'

# Split packed trigger channels
python -m opm_utility_scripts.channels.triggers my_raw.fif -o my_split_raw.fif

# Inspect trigger events
python -m opm_utility_scripts.tools.check_events --file my_raw.fif --stim di38

# 2-D helmet layout
python -m opm_utility_scripts.tools.helmetscan_2d

# Generate analog channel mapping JSON at a caller-selected path
python -m opm_utility_scripts.channels.analog.mapping --output my_mapping.json

# Rename analog channels in a FIF file
python -m opm_utility_scripts.channels.analog.rename --file my_raw.fif --newfile my_renamed_raw.fif
```

## Source-tree launcher

`run_hpi.py` is the supported launcher for running from the source tree without
installing. It uses the new grouped arguments, not the historical flat syntax:

```bash
python run_hpi.py hpi coregister
python run_hpi.py hpi check --hpi HPIbefore_raw.fif
python run_hpi.py hpi check --hpi HPIbefore_raw.fif --pol digitisation.json
python run_hpi.py hpi plot-hpi --hpi-glob '/data/**/HPI*raw.fif'
python run_hpi.py channel split-triggers my_raw.fif -o my_split_raw.fif
python run_hpi.py channel analog-mapping --output my_mapping.json
python run_hpi.py channel analog-rename --file my_raw.fif --newfile my_renamed_raw.fif
```

It delegates directly to `opmutil`'s `cli.main()` and accepts the same
arguments. An absolute path to `run_hpi.py` also works from another working
directory; recording/output paths are resolved relative to that directory.

## Public API

The channel helpers, `viz`, `io`, and `channels.analog.*` symbols below are also re-exported
(lazily) directly from the top-level `opm_utility_scripts` package, e.g.
`from opm_utility_scripts import plot_hpi_alignment` works. The `hpi.*`
symbols are not re-exported at the top level and must be imported from the
`hpi` subpackage as shown.

```python
from opm_utility_scripts.channels import (
    find_zero_location_channels,   # was TC_findzerochans
    get_hpi_output_channels,       # was TC_get_hpiout_names
    pick_low_noise_meg_chs,
)
from opm_utility_scripts.viz import (
    plot_3d, plot_hpi_alignment, plot_psd, rotate_points, create_aligned_grid,
)
from opm_utility_scripts.io import (
    get_file, get_files, get_input, get_boolean, write_bw_marker_file,
    load_datafile, load_hpifile, load_polhemus, select_best_hpi_file,
)
from opm_utility_scripts.channels.analog.mapping import generate_analog_channel_mapping   # was generate_mapping
from opm_utility_scripts.channels.analog.rename import rename_channels
from opm_utility_scripts.channels.triggers import split_trigger_channel
from opm_utility_scripts.hpi import (
    fit_hpi, fit_hpi_amplitudes, apply_transform, save_raw, compute_fit_diagnostics,
)
```

Channel helpers are implemented in `opm_utility_scripts.channels.core` and
re-exported unchanged from `opm_utility_scripts.channels`. `split_trigger_channel`
is imported from its canonical module; it is not a top-level lazy export.

Analog renaming accepts either the generated dictionary or a string JSON path:

```python
mapping = generate_analog_channel_mapping()
renamed = rename_channels("my_raw.fif", mapping)
renamed_from_json = rename_channels("my_raw.fif", "my_mapping.json")
```

The FIF argument may also be an `mne.io.BaseRaw`, which is copied. Both examples
return a loaded Raw without saving; supply `newpath="my_renamed_raw.fif"` to
save, overwriting an existing destination. See the
[channel API guide](docs/channels.md) for mapping output and
trigger-splitting details.

Direct HPI Python defaults differ from the CLI: `fit_hpi()` defaults to
`optim="rigid"` (an alias for `rigid_gof`), `localization_grid="medium"`, and
a 2-second activation window. `fit_hpi_amplitudes()` defaults to an 8-second
window and `bad_channel_policy="none"`; it estimates amplitudes and does not
accept a localization grid. To match the
`coregister`/`check` CLI baseline, use
`fit_hpi(..., optim="none", localization_grid="fine", activation_window_s=2)`;
for amplitudes, explicitly set `activation_window_s=2, bad_channel_policy="auto"`.

## Dependencies

| Group | Packages | Install extra |
|-------|----------|---------------|
| Core | `mne>=1.12`, `numpy>=1.26`, `scipy>=1.12`, `matplotlib>=3.8` | *(default)* |
| Tools | `pandas>=2.2` | `[tools]` |
| VTK visualiser | `pandas>=2.2`, `PyQt5>=5.15`, `vtk>=9.3` | `[vtk]` |
| Documentation | `zensical` | `[docs]` |
