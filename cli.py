"""Command-line entry point for opm_utility_scripts."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import runpy
import sys


_COMMANDS = {
    'hpi': {
        'coregister': {
            'module': 'opm_utility_scripts.hpi.coregister',
            'help': 'Run HPI coregistration.',
        },
        'check': {
            'module': 'opm_utility_scripts.hpi.check',
            'help': 'Run HPI quality checks.',
        },
        'plot-hpi': {
            'module': 'opm_utility_scripts.hpi.plot_hpi',
            'help': 'Plot HPI checks using the newest files matching globs.',
        },
    },
    'channel': {
        'split-triggers': {
            'module': 'opm_utility_scripts.channels.triggers',
            'help': 'Split a packed trigger channel into four bytes.',
        },
        'analog-rename': {
            'module': 'opm_utility_scripts.channels.analog.rename',
            'help': 'Rename analog channels and assign kinds and units.',
        },
        'analog-mapping': {
            'module': 'opm_utility_scripts.channels.analog.mapping',
            'help': 'Write an analog mapping JSON to --output FILE.',
        },
    },
}


try:
    _VERSION = version('opm-utility-scripts')
except PackageNotFoundError:
    _VERSION = '0.1.0'


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='opmutil',
        description='Run OPM utility scripts through a single executable.',
    )
    parser.add_argument(
        '--version',
        action='version',
        version=f'opmutil {_VERSION}',
    )
    groups = parser.add_subparsers(dest='group', required=True)
    for group, operations in _COMMANDS.items():
        group_parser = groups.add_parser(
            group,
            help='HPI processing.' if group == 'hpi' else 'Channel utilities.',
            epilog='Operations: ' + ', '.join(
                f'{name} ({meta["help"]})' for name, meta in operations.items()
            ),
        )
        group_parser.add_argument('operation', choices=list(operations))
        group_parser.add_argument('args', nargs=argparse.REMAINDER,
                                  help='Arguments passed through to the selected operation.')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _COMMANDS['hpi']:
        parser.error(f"'{argv[0]}' has moved; use 'opmutil hpi {argv[0]}' instead.")
    namespace = parser.parse_args(argv)

    module_name = _COMMANDS[namespace.group][namespace.operation]['module']
    old_argv = sys.argv
    try:
        sys.argv = [f'opmutil {namespace.group} {namespace.operation}', *namespace.args]
        runpy.run_module(module_name, run_name='__main__', alter_sys=True)
    finally:
        sys.argv = old_argv
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
