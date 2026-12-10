# Usage

## opmutil CLI

`opmutil` groups the supported HPI and channel operations. Inspection and helmet
tools remain available through their own Python module entry points.

```
usage: opmutil [-h] [--version] {hpi,channel} ...
```

HPI operations are grouped under `opmutil hpi`: `coregister`, `check`, and
`plot-hpi`. Use `opmutil hpi --help` to list operations, or append `--help` to
an operation to see its options. For analog and trigger commands, see
[Channel utilities](../channels.md).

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

# Explicitly retain the default: no rigid-refinement optimization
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
| `--save` / `--overwrite` / `--plot` | Save outputs, overwrite existing FIF files, show and save the alignment plot | off |

`--plot` saves a PNG named `<last-output-or-input-stem>_hpi_alignment.png`
alongside the last data file/output, even when `--save` is not selected.

The following behavior controls are shared by `coregister` and `check`:

| Flag | Description | Default |
|------|-------------|---------|
| `--bad-channel-policy {auto,reference,none}` | `auto`: use the reference or a clean final five-second HPI tail, warning and skipping detection if unavailable; `reference`: require `--reffile`; `none`: skip noise detection. Explicit bads and invalid geometry are still excluded | `auto` |
| `--activation-window-s` | Actual amplitude-fit duration in seconds, centred on the detected activation midpoint; insufficient activation or out-of-bounds windows raise an error. If an error is raised, try smaller window. | `8.0` |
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

Selects the newest matching Polhemus file and tries matching HPI files newest
first, skipping files without active HPI channels or detectable drive peaks,
then passes the selected paths to `check`. Matching is case-insensitive and
excludes filenames containing a `-proc` or `_proc` entity. File creation time
is used where available, with modification time as a fallback. Omit
`--pol-glob` for HPI-only plotting.

This convenience wrapper defaults to a **medium** localization grid and
`--bad-channel-policy none` unless a policy is explicitly supplied. Other
`check` options, such as `--detailed` and `--activation-window-s`, can be
appended, but **`--freq` is rejected**: the wrapper uses the checker's 33 Hz
default. Use `opmutil hpi check` or `opmutil hpi coregister` for a custom drive
frequency. Select `fine` explicitly when comparing with the recommended CLI
baseline.

```bash
opmutil hpi plot-hpi \
    --hpi-glob '/data/sub-01/**/HPI*raw.fif' \
    --pol-glob '/data/sub-01/**/digitisation*.json' \
    --localization-grid fine --activation-window-s 2 \
    --bad-channel-policy auto --detailed
```

## Python

Use opm_utility_scripts to loop through your datafiles. Run the `fit_hpi` once for each session and apply to all datafiles in that session. Write a sidecar to each file.

Python defaults differ from the shared `coregister`/`check` CLI defaults:
`fit_hpi()` uses `localization_grid="medium"`, `optim="rigid"` (the
`rigid_gof` alias), and a 8-second activation window. The shared CLI uses
`fine`, `none`, and 2 seconds. The example explicitly selects the recommended
CLI baseline. The lower-level `fit_hpi_amplitudes()` defaults to an **8-second**
activation window and `bad_channel_policy="none"`; pass
`activation_window_s=8.0` and `bad_channel_policy="auto"` to match the shared
CLI amplitude-estimation behavior. It does not accept a localization grid;
localization happens after amplitude estimation.

```python
from pathlib import Path
import mne
from opm_utility_scripts.hpi import fit_hpi, apply_transform, save_raw
from opm_utility_scripts.hpi._core import write_settings_json

hpifile, polfile = "HPIBefore_raw.fif", "digitisation.json"
fit = fit_hpi(
    hpifile, polfile, 33, optim="none",
    localization_grid="fine", activation_window_s=8.0,
)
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

## Submodules (python -m)

HPI operation modules are runnable with `python -m` directly; append `--help`
for their options:

```bash
# HPI coregistration
python -m opm_utility_scripts.hpi.coregister

# HPI quality check
python -m opm_utility_scripts.hpi.check --hpi HPIbefore_raw.fif

# Newest-file HPI plotting wrapper and its help
python -m opm_utility_scripts.hpi.plot_hpi --hpi-glob '/data/**/HPI*raw.fif'
python -m opm_utility_scripts.hpi.plot_hpi --help
```

Channel module entry points now live under `opm_utility_scripts.channels`,
including `channels.triggers`, `channels.analog.mapping`, and
`channels.analog.rename`. See [Channel utilities](../channels.md)
and [Inspection and helmet tools](../tools.md) for detailed examples.

## Source-tree launcher

`run_hpi.py` is kept as a launcher for running from the source
tree without installing:

```bash
python run_hpi.py hpi coregister
python run_hpi.py hpi check --hpi HPIbefore_raw.fif
python run_hpi.py hpi check --hpi HPIbefore_raw.fif --pol digitisation.json
python run_hpi.py hpi plot-hpi --help
```

It delegates directly to `opmutil`'s `cli.main()` and accepts the same
grouped arguments. An absolute path to the launcher also works from another
working directory.

### Migration

This is a clean break for old command and module paths: flat HPI commands
(`opmutil coregister`, `opmutil check`, `opmutil plot-hpi`) and flat launcher
arguments are no longer supported. Replace old `opm_utility_scripts.analog.*`
imports with `opm_utility_scripts.channels.analog.*`, and the old root
`opm_utility_scripts.triggers` module with
`opm_utility_scripts.channels.triggers`. The root-level lazy function exports
described below are preserved; these are not aliases for the removed modules.

## Public API

The helper functions imported below from `channels`, `viz`, `io`, and
`channels.analog.*` are also re-exported
(lazily) directly from the top-level `opm_utility_scripts` package, e.g.
`from opm_utility_scripts import plot_hpi_alignment` works. The `hpi.*`
symbols are not re-exported at the top level and must be imported from the
`hpi` subpackage as shown.

```python
from opm_utility_scripts.channels import (
    find_zero_location_channels,
    get_hpi_output_channels,
    pick_low_noise_meg_chs,
)
from opm_utility_scripts.viz import (
    plot_3d, plot_hpi_alignment, plot_psd, rotate_points, create_aligned_grid,
)
from opm_utility_scripts.io import (
    get_file, get_files, get_input, get_boolean, write_bw_marker_file,
    load_datafile, load_hpifile, load_polhemus, select_best_hpi_file,
)
from opm_utility_scripts.channels.analog.mapping import generate_analog_channel_mapping 
from opm_utility_scripts.channels.analog.rename import rename_channels
from opm_utility_scripts.channels.triggers import split_trigger_channel
from opm_utility_scripts.hpi import (
    fit_hpi, fit_hpi_amplitudes, apply_transform, save_raw, compute_fit_diagnostics,
)
```

`split_trigger_channel` is imported from its canonical module as shown; it is
not a root-level lazy export. Existing root imports such as
`from opm_utility_scripts import rename_channels` continue to resolve to the
canonical functions.
