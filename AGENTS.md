# Repository Gotchas

## Setup and Verification

- The checkout root is also the Python package root, not a parent containing `opm_utility_scripts/`. Run the following from the repository root; the parent `PYTHONPATH` prevents an installed copy from shadowing source imports.
- Python >=3.10 is required. `uv sync --locked` installs the package and CLI into `.venv`; scientific dependencies alone are insufficient for CLI tests. For a non-uv environment, use `.venv/bin/python -m pip install .`.
- `uv.lock` is tracked. Select optional extras explicitly (`--extra tools`, `--extra vtk`, `--extra docs`); subsequent uv runs can remove unselected extras, so retain the extra flag or use `uv run --no-sync` after the intended sync.

```bash
# Full synthetic and MNE-integration suite
MPLBACKEND=Agg PYTHONPATH="$(dirname "$PWD")" .venv/bin/python -m unittest discover -s tests -v
# Channel/CLI suite only
MPLBACKEND=Agg PYTHONPATH="$(dirname "$PWD")" .venv/bin/python -m unittest discover -s tests -p 'test_c*.py' -v
# Focus one test or family using a substring
MPLBACKEND=Agg PYTHONPATH="$(dirname "$PWD")" .venv/bin/python -m unittest discover -s tests -p test_channels.py -k mapping_main -v
```

- `tests/test_hpi_versions.py` is a recording-processing comparison utility, not an automated suite. It writes FIFs/figures/sidecars and inserts the checkout parent into `sys.path`; `test_hpi.py` imports it via `opm_utility_scripts.tests`, which is not packaged.
- For installed-artifact tests, use a clean temporary source copy without `build/` or `*.egg-info`, build wheel/sdist, and install the wheel non-editably. Run outside the checkout with `PYTHONPATH` unset and assert module origins are in the new environment. Copied test harnesses must not inject the source path.
- Verified baseline on 2026-12-10: all 51 channel/CLI tests pass; the 52 HPI tests report 2 failures/3 errors. `test_hpi_only_cli_forwards_grid_and_records_setting` has a stale grid expectation and missing mock `raw_orig`; `test_actual_sequential_amplitude_estimation`, `test_noise_exclusion_before_amplitudes`, and `test_projector_alignment_error_and_no_peaks` hit short activation against the 8-second API default. Recheck before attributing these to a change; do not alter scientific defaults just to hide them.

## Wiring and Contracts

- `pyproject.toml` explicitly enumerates packages and maps `opm_utility_scripts` to `.`. New subpackages need package-list/mapping updates; preserve the analog JSON and tools CSV/MAT package-data rules.
- `cli.py` owns grouped dispatch (`opmutil hpi ...`, `opmutil channel ...`) via `runpy` and temporary `sys.argv`. Argument aliases/defaults belong to the operation parsers; preserve forwarding and `sys.argv` restoration. Flat HPI commands and old `analog.*`/root `triggers` imports are intentionally unsupported.
- Source launcher: `.venv/bin/python run_hpi.py hpi check --help` (also accepts `channel ...`); it sets up source imports and works via an absolute path from another cwd. Use canonical `python -m` entry points, not direct execution of relocated package files.
- Root exports, `channels` helpers and `hpi` exports are lazy. Preserve canonical function identity and avoid eager imports of executable modules: they cause `python -m` duplicate-import warnings and can load optional GUI dependencies.
- HPI scientific implementation lives in `hpi/_core.py`; shared CLI controls live in `hpi/_options.py`. `_core` binds public channel helpers directly, and tests patch those bound names. Module-qualified rewiring can invalidate mocks.
- Trust signatures/parsers over documentation tables: shared HPI CLI defaults are grid `fine`, optimization `none`, activation 2 seconds and bad-channel policy `auto`; `fit_hpi()` defaults to grid `medium` and `optim='rigid'`. `fit_hpi_amplitudes()` defaults to 8 seconds and policy `none`, and accepts no localization-grid argument. `plot_hpi` defaults to grid `medium` and policy `none`, and rejects `--freq`.

## Data and Resource Safety

- Analog CLI renaming overwrites the input when `--newfile` is omitted; explicit rename and trigger destinations also overwrite existing files. Validate with synthetic/temp FIFs, never real recordings.
- `rename_channels()` accepts a string FIF path or `mne.io.BaseRaw` (copied), not a `Path`; mappings accept a dict or string JSON path. Missing `type` still renames but skips kind/unit assignment.
- Analog mapping has 16 intentional entries; omitted `ai*` channels are not missing work. Keep generated mapping and bundled JSON consistent. `mapping.main([])` returns the dict silently; only `--output FILE` writes, and bundled-resource destinations are rejected.
- Trigger splitting casts to `uint32`; full-width packed-trigger FIF fixtures need `fmt='double'` on input, since default single precision loses low bits. Invalid float casts are NumPy/platform-dependent, not validated input.
- `pick_low_noise_meg_chs()` returns noisy names despite its name. HPI output indices use exact names (`hpiout1` must not match `hpiout11`); flat outputs are excluded.
- Tools resources stay beside their owners: `helmetscan_2d` uses `hedscan_layout.mat`; `helmetscan_3d_vtk` uses `data_sensors.csv`. `[tools]` adds pandas; `[vtk]` adds pandas/PyQt5/VTK. Tk is an interpreter prerequisite for the 2-D file dialog. Helmet modules have no `--help` parser and launch dialogs; do not use their execution as a headless smoke test.

## Documentation

- README is a short gateway; detailed CLI/API and migration guidance belongs in `docs/`. Navigation and the Pages base URL are configured in `zensical.toml`; generated `site/` is ignored.
- Validate documentation with `uv run --locked --extra docs zensical build --clean --strict`. `.github/workflows/docs.yml` runs the equivalent locked build on Python 3.13; it does not run the Python test suite.
- Preserve build-only PRs and main-only Pages deployment with deployment permissions confined to the deploy job. One-time repository Pages setup is documented in `docs/index.md#publishing`; a local build is not evidence of deployment.
