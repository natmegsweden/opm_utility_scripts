# Inspection and Helmet Tools

These three tools are standalone **module entry points**, not grouped
`opmutil` operations. There is no `opmutil tools` group or
`opmutil channel check-events` command. Use the installed package with
`python -m`, not direct execution of files under `tools/`.

For general installation, see [Installation](index.md#installation). For packed
digital-trigger splitting before inspection, see [Channel Utilities](channels.md).

## Setup and entry points

Python 3.10 or newer is required. From the checkout root, install into your
chosen Python environment:

```bash
python -m pip install .             # check_events: core dependencies only
python -m pip install ".[tools]"   # 2-D viewer: adds pandas>=2.2
python -m pip install ".[vtk]"     # 3-D viewer: pandas>=2.2, PyQt5>=5.15, vtk>=9.3
```

The core dependencies include MNE, NumPy, SciPy, and Matplotlib. The `vtk`
extra already includes pandas; installing both extras is not necessary for the
3-D viewer. Tk support is an **interpreter/system prerequisite**, not a pip
extra. The 2-D module imports Tk even when a CSV path is supplied through its
API. `check_events` needs Tk only when using its file dialog.

```bash
python -m opm_utility_scripts.tools.check_events --help
python -m opm_utility_scripts.tools.check_events --file input_raw.fif --stim di38
python -m opm_utility_scripts.tools.helmetscan_2d
python -m opm_utility_scripts.tools.helmetscan_3d_vtk
```

Both helmet module commands open file dialogs; they have no argument parser,
CSV-path flag, or `--help` mode. Launch them only in a graphical session.
Matplotlib needs an interactive backend for the 2-D view, and Qt/VTK need a
working graphical display and rendering environment for the 3-D view.

If you use uv, the equivalent project commands from the checkout root are:

```bash
uv run python -m opm_utility_scripts.tools.check_events --help
uv run --extra tools python -m opm_utility_scripts.tools.helmetscan_2d
uv run --extra vtk python -m opm_utility_scripts.tools.helmetscan_3d_vtk
```

uv resolves/installs the project and selected extra; it does not supply Tk or
a graphical display. These commands may update the uv environment or lockfile.
For source-only event checks with an existing environment, the checkout itself
is the package root, so expose its **parent** on `PYTHONPATH`:

```bash
MPLBACKEND=Agg PYTHONPATH="$(dirname "$PWD")" \
    .venv/bin/python -m opm_utility_scripts.tools.check_events --help
```

`Agg` is useful for headless checks, not interactive helmet viewing.

## Trigger-event inspection

### CLI and output

```bash
# Specify the digital input explicitly rather than relying on the default.
python -m opm_utility_scripts.tools.check_events --file input_raw.fif --stim di1
```

| Argument | Behavior when omitted |
| --- | --- |
| `--file FILE` | Opens the shared Tk single-file dialog, initially at `/data`. |
| `--stim CHANNEL` | Selects `di38` in the CLI. |

The script first checks that the selected path is an existing file. A cancelled
dialog or missing path prints an invalid-path message rather than inspecting a
recording. This path check does not validate FIF contents, and this case does
not explicitly set a failing exit status. FIF reading uses
`preload=False, allow_maxshield=True`; extraction still reads the selected
signal data as needed.

The report prints counts for each code (in hexadecimal), median intervals to
the previous (`ITI_pre`) and next (`ITI_post`) event, and the 5th-95th percentile
ranges after excluding intervals greater than twice the corresponding median.
The overall line shows the event count, median interval, unfiltered minimum,
and maximum interval after the same upper cutoff. These are **inter-event
intervals**, not pulse durations. Although a heading says "Sequence of event
codes", the implementation does not print the full sequence there.

No FIF, event file, or plot is saved. The reporting function returns `None`;
use the extraction API to obtain the event array.

### APIs and extraction rules

```python
from opm_utility_scripts.tools.check_events import (
    check_events,
    extract_events_from_raw,
)

# Actual signatures:
# extract_events_from_raw(raw, stim_channel='di1')
# check_events(fif_path, stim_channel)
```

**The extraction API defaults to `di1`, unlike the CLI's `di38`.**
`check_events()` requires an explicit `stim_channel` argument.

If the requested channel exists, extraction calls
`mne.find_events(raw, stim_channel=stim_channel, shortest_event=1)`, leaving
other MNE settings at their defaults. In particular, it does not apply the
analog fallback's ten-sample rule. A present but flat digital channel does
**not** trigger fallback. MNE governs digital onset/transition behavior and
sample numbering; the console message “Channel 'stim' found” is generic, not
the actual channel name.

If the requested channel is absent, the fallback:

1. Selects all channel names starting with the case-sensitive prefix `ai`.
   With none, it raises `ValueError("No trigger channels found in the data.")`.
2. Copies the Raw, reads these channels, and thresholds stored values with
   **`> 2.5`**. Equality to 2.5 is low; there is no unit conversion, calibration,
   threshold option, or hysteresis.
3. Converts every suffix after `ai` to an integer and sorts numerically.
   Ascending channels get weights `1, 2, 4, ...` according to their position
   in that sorted list, **not** their suffix number. With only `ai2` and
   `ai10`, `ai2` is bit 0 and `ai10` is bit 1; gaps do not reserve bits.
4. Adds the active bit weights to form a packed code and selects only
   **positive changes in that combined numeric code**. A nonzero-to-larger
   transition can qualify without returning to zero; a decrease is ignored
   even if some individual bit rises. A code already high at the first sample
   is not reported as an onset.
5. Keeps a candidate only if its exact new combined code remains unchanged
   for **at least 10 consecutive samples**, including the onset. This is
   `10 / raw.info['sfreq']` seconds, not a fixed time duration. A qualifying
   run can end at the last sample; a nine-sample run is rejected.

The result is an `(n_events, 3)` NumPy array. In the fallback its rows are
`[zero_based_onset_index, 0, combined_code]`, with an `(0, 3)` array when no
onsets qualify. The middle column is always zero, even after a nonzero code.
The fallback does **not** add `raw.first_samp`; MNE's digital branch does.
For cropped/nonzero-first-sample data, account for this difference before
mixing the results with MNE event workflows. The report divides samples by
`sfreq` without subtracting `first_samp`; intervals are unaffected by a
constant offset, but absolute times need care.

### Safe in-memory example

This example creates no recording files and does not open a GUI:

```python
import mne
import numpy as np
from opm_utility_scripts.tools.check_events import extract_events_from_raw

data = np.zeros((1, 100))
data[0, 10:20] = 3
data[0, 40:50] = 5
raw = mne.io.RawArray(
    data, mne.create_info(["di1"], sfreq=1000, ch_types="stim"),
    verbose=False,
)
events = extract_events_from_raw(raw)  # default API channel: di1
np.testing.assert_array_equal(events, [[10, 0, 3], [40, 0, 5]])
```

For a caller-owned FIF, `check_events("input_raw.fif", stim_channel="di38")`
prints the report without saving anything.

### Limits and error cases

- Zero or one extracted event cannot produce the overall interval reductions;
  `check_events()` can warn and raise on empty arrays. Use extraction directly
  and check `len(events) >= 2` before requesting a timing report.
- Names such as `ai_aux` fail integer suffix parsing. Duplicate numeric suffixes,
  excessive bit counts, nonfinite values, and threshold units are not validated.
  Inspect channel names and levels rather than treating fallback as a general
  trigger decoder.
- If a digital channel exists, MNE errors propagate; extraction does not retry
  using analog inputs. Missing/corrupt FIFs and unreadable data also propagate
  errors from the underlying reader.
- For byte-wise inspection of packed digital triggers, first use the splitting
  workflow in [Channel Utilities](channels.md), then select an added `trig*`
  channel explicitly. Fallback codes are not the same contract as that splitter.

## 2-D helmet scan viewer

```bash
python -m opm_utility_scripts.tools.helmetscan_2d
```

The Tk dialog initially points to
`/home/administrator/.local/share/HEDscan` and filters `*locations.csv`.
The chosen filename must end in `_helmetscan_locations.csv`; cancellation or
a different suffix prints an error and exits. These are dialog checks only;
passing a path to the API bypasses the suffix check.

### CSV and layout contract

The CSV is read with `pandas.read_csv()` defaults: comma-separated, with a
header row. There must be at least three columns; **column positions**, not
header names, determine their meaning:

| Zero-based column | Expected content |
| --- | --- |
| `0` | Sensor/channel name string. Text before its first `_` is displayed. |
| `1` | Not read by this viewer. |
| `2` | Slot text containing the first four characters of a layout label, e.g. `R101`. |

Rows represent occupied slots; missing slots are marked empty. For each layout
label the viewer uses pandas `str.contains(label[:4])` (regex matching, not
exact equality) and takes the **first matching row**. Duplicate matches are
not rejected. Keep the name and slot columns populated with strings; missing
or nonstring cells can fail string operations/masking.

The following illustrates column ordering only; it is not a complete scan or
a usable 3-D helmet geometry:

```csv
Channel,Unused,Coil Name,sensor_x,sensor_y,sensor_z
OPM001_bz,,R101,0.03,0.08,0.04
OPM002_bz,,R102,0.04,0.07,0.05
```

The first two underscore-separated parts of the CSV basename become the title,
so use a basename such as `20261210_095500_helmetscan_locations.csv`. A basename
with fewer than two parts can raise an indexing error in the API.

The default layout is `tools/hedscan_layout.mat`, resolved as
`Path(__file__).parent / 'hedscan_layout.mat'` beside the installed module,
**not relative to the working directory**. It is bundled as package data.
The MATLAB `layout` structure must provide `pos` (2-D positions), `label`,
and `outline` in the structure accessed by the code. The additional bundled
`fieldlinebeta2bz_helmet.mat` is not this viewer's default.

### API, controls, and output

```python
from opm_utility_scripts.tools.helmetscan_2d import plot_helmetscan

# Opens the plot; no automatic file output.
plot_helmetscan("20261210_095500_helmetscan_locations.csv")
# Optional caller-owned layout:
# plot_helmetscan(csv_path="...", mat_file_path="custom_layout.mat")
```

The signature is `plot_helmetscan(csv_path=None, mat_file_path=None)`.
It draws black outlines, green occupied-slot markers with channel labels,
and red empty-slot markers in a 10-by-8-inch Matplotlib figure with axes hidden.
It calls `plt.show()` and returns `None`; there is no automatic save/export.
An interactive backend's normal toolbar provides pan, zoom, reset, and save
controls when available. Close the plot window to finish viewing.

There is no schema validation or graceful recovery for missing CSV columns,
unreadable files, incompatible MATLAB layouts, or missing Tk/display support.

## 3-D VTK helmet scan viewer

```bash
python -m opm_utility_scripts.tools.helmetscan_3d_vtk
```

The Qt dialog selects one existing `*.csv` file, uses a nonnative dialog, and
includes hidden files/directories. It has no hard-coded initial directory.
Cancellation returns `None`, which the main script passes to `read_csv()`;
cancellation is not handled as a clean exit.

### CSV and slot-template contract

Unlike the 2-D viewer, this viewer addresses **exact header names**, so column
order is immaterial:

| Header | Expected content |
| --- | --- |
| `Coil Name` | Occupied slot ID, e.g. `R101`, without the template's `_bz` suffix. |
| `Channel` | String label; its final three characters are removed for display, e.g. `OPM001_bz` becomes `OPM001`. |
| `sensor_x`, `sensor_y`, `sensor_z` | Numeric 3-D sensor coordinates in a common coordinate frame. |

Use a header row and one position/label row per occupied slot. Every row becomes
a mesh point and label; duplicates, unknown slots, missing values, and repeated
component rows are not filtered or validated. No coordinate-unit conversion is
performed. The viewer's marker radii are `0.004` and `0.005`, and its edge-slot
offset is `0.02`, in the input coordinate units; these scales assume metre-like
coordinates. The small CSV above only demonstrates headers and is insufficient
for the 3-D triangulation and empty-slot estimation.

The default slot template is `tools/data_sensors.csv`, resolved beside the
installed module with `Path(__file__).parent / 'data_sensors.csv'` and bundled
as package data. It has 144 rows and headers
`Labels,X_Pos,Y_Pos,Height,Width`. The code uses only `Labels`, `X_Pos`, and
`Y_Pos`; it strips the last three characters of labels such as `R101_bz` to
obtain slot IDs. Its 2-D template coordinates are for neighbour selection,
not replacements for measured 3-D sensor coordinates. The module entry point
does not offer a template override flag.

### Geometry, controls, and output

Measured positions are centred for a spherical-angle projection, triangulated
with SciPy Delaunay in that 2-D projection, and connected using the original
3-D points. `plot_3d(senspos, senslabel, smooth_iterations=50,
relaxation_factor=0.1, apply_smoothing=False)` returns VTK polydata; the main
script uses the default **unsmoothed** mesh. It does not fit a physical helmet
surface or validate the spatial calibration.

Empty slots are the template IDs absent from `Coil Name`. For ordinary slots,
the algorithm averages up to four occupied neighbours within radius `1` in
the template's 2-D coordinates. Special boundary slots use a selected slot in
the same row and subtract `0.02` from its measured z coordinate. These are
**approximate display positions**, not measured sensor locations.

The 800-by-600 VTK window has a black background, an opaque orange mesh, white
occupied-point spheres and labels, and red empty-slot spheres with bold red
labels. The standard VTK trackball-camera interaction provides left-drag
rotation, middle-drag panning, right-drag dolly/zoom, and mouse-wheel zoom.
Close the window to end the interactive session.

`render_visualization(smoothed_poly_data, senslabel,
empty_slots_aprox_positions)` starts the interactor and returns `None` after
it finishes. Neither the module command nor this function automatically writes
a mesh, corrected scan, screenshot, or recording.

### Limits and error cases

- Too few points or degenerate projected geometry can fail Delaunay
  triangulation. A point at the computed centre gives a zero radius during
  projection; nonfinite coordinates can also fail. There is no minimum-row
  validation or geometry repair.
- Sparse scans can leave no neighbours, causing division by zero, or select
  a neighbour absent from the input, causing an indexing error. Boundary
  searches do not comprehensively validate their candidate slot IDs.
- Missing headers, nonnumeric coordinates, unusable label strings, missing
  PyQt5/VTK, and display/rendering failures are not caught by the main script.
  Inspect the exported scan and use an adequately populated, geometrically
  valid dataset rather than relying on this viewer to repair it.

All three tools are inspection/visualisation utilities. They do not modify
their input FIF or scan CSV, and their viewers do not save outputs implicitly.
