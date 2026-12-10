# Channel Utilities

The `channels` package handles analog channel names and metadata, packed
triggers, and channel selection for HPI processing. These utilities need only
the core installation described in the [overview](index.md#installation).

## Quick Start

```bash
opmutil channel --help

# Create a mapping you can inspect and customize
opmutil channel analog-mapping --output my_mapping.json

# Preserve the input recording by selecting a separate output
opmutil channel analog-rename --file input_raw.fif \
    --map my_mapping.json --newfile renamed_raw.fif

# Split a packed digital trigger into four STIM channels
opmutil channel split-triggers input_raw.fif -t di1 -o split_raw.fif
```

With uv, prefix commands with `uv run`, for example
`uv run opmutil channel --help`. From an uninstalled checkout,
`python run_hpi.py channel ...` accepts the same arguments.

!!! warning "Protect input recordings"
    Analog renaming **overwrites the input FIF when `--newfile` is omitted**.
    Both analog renaming and trigger splitting overwrite existing destinations.
    Use separate output paths and validate mappings on copies before processing
    real recordings. Neither operation has an `--overwrite` opt-in flag.

## Analog Mapping

### Generate a JSON File

```bash
opmutil channel analog-mapping --output my_mapping.json
python -m opm_utility_scripts.channels.analog.mapping --output my_mapping.json
```

| Option | Behavior | Default |
|--------|----------|---------|
| `--output FILE` | Write JSON, replacing an existing destination | no file written |

Without `--output`, the CLI exits silently: it neither writes nor prints the
mapping. A caller-selected destination must have an existing parent directory.
The bundled `channels/analog/analog_channel_mapping.json` is protected against
being selected as output, including through a symlink.

### Default Mapping

The generator and bundled JSON contain the same 16 entries. All assigned units
are volts; entries describe channel metadata rather than rescaling samples.

| Hardware Channels | New Names | MNE Type |
|-------------------|-----------|----------|
| `ai1`, `ai2`, `ai3` | `Acc2X`, `Acc2Y`, `Acc2Z` | misc |
| `ai5` | `ECG` | ecg |
| `ai6`, `ai7` | `EOG1`, `EOG2` | eog |
| `ai8` | `RESP` | resp |
| `ai9`, `ai10`, `ai11` | `Acc1X`, `Acc1Y`, `Acc1Z` | misc |
| `ai15`, `ai16`, `ai17` | `EyeLX`, `EyeLY`, `EyeLP` | misc |
| `ai18`, `ai19`, `ai20` | `EyeRX`, `EyeRY`, `EyeRP` | misc |

Other `ai*` channels are intentionally omitted and left unchanged. Check that
this wiring matches your recording before applying the default mapping.

### Python API and Custom Mappings

```python
from opm_utility_scripts.channels.analog.mapping import generate_analog_channel_mapping

mapping = generate_analog_channel_mapping()
mapping["ai5"]["newname"] = "ECG_custom"
```

Each entry maps an existing name to `newname` and optional `type` metadata.
`type.kind` and `type.unit` are integer MNE FIFF constants. For example:

```python
from mne._fiff.constants import FIFF

custom_mapping = {
    "ai5": {
        "newname": "ECG_custom",
        "type": {"kind": FIFF.FIFFV_ECG_CH, "unit": FIFF.FIFF_UNIT_V},
    }
}
```

The generator returns a dictionary without file I/O. The mapping module also
exposes the CLI entry point for callers that need optional JSON output:

```python
from opm_utility_scripts.channels.analog import mapping as mapping_module

mapping = mapping_module.main([])  # Return a dictionary; no file or printed output
mapping = mapping_module.main(["--output", "my_mapping.json"])
```

## Analog Renaming

```bash
# Use the bundled mapping, independently of your working directory
opmutil channel analog-rename --file input_raw.fif --newfile renamed_raw.fif

# Equivalent module entry point with a caller-owned mapping
python -m opm_utility_scripts.channels.analog.rename \
    --file input_raw.fif --map my_mapping.json --newfile renamed_raw.fif
```

| Option | Behavior | Default |
|--------|----------|---------|
| `--file FILE` | Input FIF; provide a valid path | none; no file dialog |
| `--map JSON` | Mapping JSON path | bundled mapping |
| `--newfile FILE` | Output FIF, overwriting if it exists | overwrite input |

### Python API

```python
from opm_utility_scripts.channels.analog.mapping import generate_analog_channel_mapping
from opm_utility_scripts.channels.analog.rename import rename_channels

mapping = generate_analog_channel_mapping()
renamed = rename_channels("input_raw.fif", mapping)
renamed_from_json = rename_channels("input_raw.fif", "my_mapping.json")

# Optional save; an existing destination is overwritten
saved = rename_channels("input_raw.fif", mapping, newpath="renamed_raw.fif")
```

`rename_channels(fif, mapping, newpath=None)` returns a loaded
`mne.io.BaseRaw`. The FIF argument accepts a **string path** or an already-loaded
Raw, which is copied. Convert a `Path` to `str` before using it as the FIF or
JSON mapping argument. With no `newpath`, the API does not save.

Only matching names are changed; absent mapping keys are ignored. An entry
without `type` still renames but leaves kind and unit unchanged. Renaming does
not convert signal amplitudes. Supply complete metadata and unique target names;
the helper is not a mapping-schema or duplicate-name validator.

## Trigger Splitting

```bash
# Default input channel di1; default output input_trig_raw.fif
opmutil channel split-triggers input_raw.fif

opmutil channel split-triggers input_raw.fif \
    --trigger-channel di38 --output-file split_raw.fif

python -m opm_utility_scripts.channels.triggers input_raw.fif -o split_raw.fif
```

| Argument / Option | Behavior | Default |
|-------------------|----------|---------|
| `input_file` | Input FIF | required |
| `-t`, `--trigger-channel` | Packed 32-bit input channel | `di1` |
| `-o`, `--output-file` | Output FIF, overwriting if it exists | derived filename |

Without an output argument, `input_raw.fif` becomes `input_trig_raw.fif`.
For filenames not ending in `_raw.fif`, the output is `<stem>_trig.fif`.
The original channels remain, and four new STIM channels are appended:

| Channel | Packed Bits | Meaning |
|---------|-------------|---------|
| `trig0` | 0-7 | least-significant byte |
| `trig1` | 8-15 | second byte |
| `trig2` | 16-23 | third byte |
| `trig3` | 24-31 | most-significant byte |

### Python API

```python
import mne
from opm_utility_scripts.channels.triggers import split_trigger_channel

raw = mne.io.read_raw_fif("input_raw.fif", preload=True)
split_raw = split_trigger_channel(raw, trig_channel="di1")
```

The API returns a copy without saving. The input channel must exist, and the
recording must not already contain the `trig0` through `trig3` output names.
Outputs contain integer byte values represented as floating-point samples.

!!! warning "Packed-trigger precision"
    Values are cast to `uint32`; fractional, negative, nonfinite, and out-of-range
    inputs are not validated. Invalid casts can be platform-dependent. Full-width
    packed FIF inputs should be saved with `fmt="double"`, because default
    single precision can lose low bits before splitting. Splitting cannot
    recover bits already lost when the input was saved.

For event-code counts and timing inspection rather than splitting, see
[Check Events](tools.md#trigger-event-inspection). If analog `ai*` channels encode triggers,
inspect or extract those events before analog renaming removes the `ai*` names
used by the inspection tool's fallback.

## Channel Helpers

These helpers have no CLI operations. Import them from the public package:

```python
from opm_utility_scripts.channels import (
    find_zero_location_channels,
    get_hpi_output_channels,
    pick_low_noise_meg_chs,
)

# raw is an already-loaded recording
invalid_locations = find_zero_location_channels(raw.info)
hpi_names, hpi_indices = get_hpi_output_channels(raw)
noisy_names = pick_low_noise_meg_chs(raw, n_std=2, fmax=150)
```

### Invalid Sensor Locations

`find_zero_location_channels(info, tolerance=None)` returns a NumPy array of
magnetometer names with nonfinite positions or all three position components
within 1 mm of zero. This is an axis-aligned test, not a spherical radius.
The deprecated `tolerance` argument has no effect; supplying it emits a
`DeprecationWarning`. Existing bad channels follow MNE's default pick exclusion.

### Active HPI Outputs

`get_hpi_output_channels(raw)` selects MISC channels whose names contain `out`
and whose variance exceeds `1e-25`. It returns a list of names and an `int64`
array of exact original-channel indices, so overlapping names such as `hpiout1`
and `hpiout11` remain distinct. Flat outputs are excluded. Provide a recording
with MISC channels and enough samples for PSD calculation.

### Noisy MEG Channels

Despite its name, `pick_low_noise_meg_chs(raw, n_std=2, fmax=150)` returns the
**noisy** MEG channel names, not the quiet ones. It estimates each channel's
noise floor from a median Welch amplitude spectrum below `fmax`, then returns
names at or above the mean floor plus `n_std` standard deviations. It prints
the discarded names but does not set `raw.info["bads"]` or remove channels.
With identical noise floors, the strict quiet-channel comparison can classify
all channels as noisy; inspect results before using them as an exclusion list.

## Imports and Migration

Helpers are implemented in `opm_utility_scripts.channels.core` and lazily
re-exported as the same functions from `channels` and the package root.
`generate_analog_channel_mapping` and `rename_channels` also retain their
root-level exports. `split_trigger_channel` is available from its canonical
`channels.triggers` module, not as a root-level export.

Old `opm_utility_scripts.analog.*` and root `opm_utility_scripts.triggers`
imports are unsupported. Use the paths shown above and `python -m` for module
execution; do not directly execute relocated package files. See the
[migration overview](index.md#command-groups-and-migration).
