# OPM Utility Scripts

Utilities for FieldLine OPM-MEG data processing: HPI coregistration, quality
checks, visualization, and channel tools.

## Documentation

**[Read the published documentation](https://natmegsweden.github.io/opm_utility_scripts/)**
for installation, command options, Python APIs, and processing guidance.
The documentation sources are also available in this repository:

- [Overview and migration](docs/index.md)
- [HPI CLI and API guide](docs/hpi/hpi.md)
- [HPI recommendations](docs/hpi/hpi-recommendations.md)
- [Channel utilities](docs/channels.md)
- [Inspection and helmet tools](docs/tools.md)

## Install

Python **3.10 or newer** is required. From the root of a cloned repository,
install into your chosen Python environment:

```bash
pip install .
```

Optional extras are `tools` (pandas for helmet tools), `vtk` (pandas, PyQt5,
and VTK for the 3-D visualizer), and `docs` (the documentation builder), for
example `pip install ".[tools]"`. With uv, use `uv sync --locked` and prefix
commands with `uv run --locked`.

## Quick start

After installation, inspect the available commands without reading or writing data:

```bash
opmutil --help
opmutil hpi check --help
opmutil channel --help
```

From an uninstalled checkout with dependencies available, use
`python run_hpi.py hpi check --help`; the launcher accepts the same grouped
arguments. See the guides above for recording-processing examples.

**Protect input recordings:** analog renaming overwrites the input FIF when
`--newfile` is omitted. Analog renaming and trigger splitting also overwrite
existing destinations. Choose separate output paths and test on copies; see
the [channel safety guidance](docs/channels.md#quick-start).

## Local documentation and publishing

From the repository root:

```bash
uv run --locked --extra docs zensical serve
uv run --locked --extra docs zensical build --clean --strict
```

See [Publishing](docs/index.md#publishing) for GitHub Actions and Pages setup.
