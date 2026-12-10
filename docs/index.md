# OPM Utility Scripts

Utility package for Fieldline OPM-MEG data processing.

For a practical walkthrough of HPI fitting, grid selection, and fit inspection,
see the [HPI Recommendations](hpi/hpi-recommendations.md).

## Installation

```bash
# Core install (HPI coregistration + channel utilities)
pip install .

# Include helmet visualization tools that need pandas
pip install ".[tools]"

# Include the 3-D VTK visualiser (also needs pandas, PyQt5, vtk)
pip install ".[vtk]"

# Build or preview this documentation
pip install ".[docs]"
```

After installation the `opmutil` executable is available on `PATH`.

Python 3.10 or newer is required. For local development without installation,
use `python run_hpi.py hpi check --help` or
`python run_hpi.py channel split-triggers --help`. The launcher accepts the
same grouped arguments as `opmutil` and works via an absolute path from another
working directory. See the [source-tree launcher](hpi/hpi.md#source-tree-launcher).

## Package layout

```
opm_utility_scripts/
├── __init__.py                       Public API
├── cli.py                            opmutil console-script entry point
├── channels/
│   ├── __init__.py                   Lazy public channel helper exports
│   ├── core.py                       Channel selection and HPI output helpers
│   ├── triggers.py                   Split packed trigger channels
│   └── analog/
│       ├── __init__.py               Lazy analog function exports
│       ├── mapping.py                Generate analog channel mapping
│       ├── rename.py                 Rename analog channels in FIF files
│       └── analog_channel_mapping.json  Bundled default mapping (16 entries)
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
│   ├── helmetscan_3d_vtk.py          Interactive 3-D helmet scan visualization
│   ├── hedscan_layout.mat            HEDscan layout file
│   ├── fieldlinebeta2bz_helmet.mat    Additional helmet layout resource
│   └── data_sensors.csv              Sensor slot template for 3-D visualization
├── archive/                          Historical sources, not installed
└── run_hpi.py                        Supported source-tree launcher
```

## Command Groups and Migration

```bash
opmutil --help
opmutil hpi --help
opmutil channel --help
opmutil hpi coregister --help
opmutil channel analog-rename --help
```

HPI operations are `coregister`, `check`, and `plot-hpi`. Channel operations
are `split-triggers`, `analog-rename`, and `analog-mapping`. Operation arguments
are passed to their owning parsers; use the operation's `--help` for defaults.
See the [HPI CLI and API guide](hpi/hpi.md).

| Removed command or import | Replacement |
|---------------------------|-------------|
| `opmutil coregister`, `check`, `plot-hpi` | `opmutil hpi coregister`, `check`, `plot-hpi` |
| `python run_hpi.py check` | `python run_hpi.py hpi check` |
| `opm_utility_scripts.analog.mapping` | `opm_utility_scripts.channels.analog.mapping` |
| `opm_utility_scripts.analog.rename` | `opm_utility_scripts.channels.analog.rename` |
| `opm_utility_scripts.triggers` | `opm_utility_scripts.channels.triggers` |

This is a clean break: old module paths have no compatibility wrappers and flat
HPI commands fail with migration guidance. Existing public imports from
`opm_utility_scripts.channels` and top-level lazy function exports remain valid.
Use console commands or `python -m`, not direct execution of relocated package
files. Historical sources in `archive/` are not supported runtime entry points.

## Channel Utilities

See the dedicated [Channels guide](channels.md) for:

- Analog mapping generation, the 16-entry default, and custom dictionary/JSON mappings.
- Analog renaming through the CLI and Python API, including overwrite behavior.
- Packed-trigger splitting, output filenames, and precision requirements.
- Invalid sensor locations, active HPI outputs, and noisy-channel helpers.

## Inspection and Helmet Tools

See the dedicated [Tools guide](tools.md) for event-code and timing inspection,
2-D helmet layouts, and interactive 3-D helmet visualization. It covers CLI/API
usage, CSV input formats, bundled resources, and optional GUI dependencies.
These tools use Python module entry points, not `opmutil channel` operations.

## Documentation Development

From the repository root, after installing `.[docs]`:

```bash
zensical build --strict
zensical serve
```

Navigation and theme settings live in `zensical.toml`; source pages are in
`docs/`, and generated output is in the ignored `site/` directory.

For the locked uv environment used by CI:

```bash
uv sync --locked --extra docs
uv run --no-sync zensical build --clean --strict
uv run --no-sync zensical serve
```

### Publishing

The documentation is published to
[GitHub Pages](https://natmegsweden.github.io/opm_utility_scripts/)
by `.github/workflows/docs.yml`.

1. In the repository's **Settings > Pages**, select **GitHub Actions** as the
   build and deployment source. This is a one-time repository setup.
2. Push documentation changes to `main`, or run the **Documentation** workflow
   manually with `main` selected.
3. Review the workflow's deployment URL after its strict build and deployment
   succeed. Any configured `github-pages` environment approval must be granted
   before deployment can complete.

Pull requests targeting `main` run the same strict build but never deploy.
Manual runs on other branches also build without publishing. The workflow uses
Python 3.13 and dependencies from `uv.lock`; no personal access token, deploy
key, or `gh-pages` branch is required. Only the deployment job receives Pages
write and OIDC permissions.

## Dependencies

| Group | Packages | Install extra |
|-------|----------|---------------|
| Core | `mne>=1.12`, `numpy>=1.26`, `scipy>=1.12`, `matplotlib>=3.8` | *(default)* |
| Tools | `pandas>=2.2` | `[tools]` |
| VTK visualiser | `pandas>=2.2`, `PyQt5>=5.15`, `vtk>=9.3` | `[vtk]` |
| Documentation | `zensical` | `[docs]` |
