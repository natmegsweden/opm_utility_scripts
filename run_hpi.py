#!/usr/bin/env python3
"""Source-tree launcher for the grouped ``opmutil`` console script.

Preferred usage after installation::

    opmutil hpi coregister
    opmutil hpi check --pol ...
    opmutil hpi plot-hpi --hpi-glob '/data/**/HPI*raw.fif'
    opmutil channel split-triggers my_raw.fif -o my_split_raw.fif
    opmutil channel analog-rename --file my_raw.fif --newfile my_renamed_raw.fif
    opmutil channel analog-mapping --output my_mapping.json

For local development without installation, use the same grouped arguments::

    python run_hpi.py hpi check --pol ...
    python run_hpi.py channel analog-mapping --output my_mapping.json

An absolute launcher path works from other working directories. Historical
flat HPI commands are not supported. Mapping generation writes only with --output;
analog renaming overwrites the input when --newfile is omitted, and both
renaming and trigger splitting overwrite existing destinations.
"""
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent

# Insert the project parent only when running from the source tree.
if (_here / 'pyproject.toml').exists():
    _pkg_root = str(_here.parent)
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)

from opm_utility_scripts.cli import main


if __name__ == '__main__':
    raise SystemExit(main())
