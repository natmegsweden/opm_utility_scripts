"""Grouped CLI/entry-point regressions against the checkout, not installed tests.

Fresh processes explicitly select repo.parent because an installed distribution
can otherwise shadow this unusual package-root source layout.
"""

import argparse
import importlib
from importlib import resources
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
from mne._fiff.constants import FIFF
import numpy as np

from opm_utility_scripts import cli


REPO = Path(__file__).resolve().parents[1]
OPERATIONS = {
    "hpi": {"coregister": "opm_utility_scripts.hpi.coregister",
            "check": "opm_utility_scripts.hpi.check",
            "plot-hpi": "opm_utility_scripts.hpi.plot_hpi"},
    "channel": {"split-triggers": "opm_utility_scripts.channels.triggers",
                "analog-rename": "opm_utility_scripts.channels.analog.rename",
                "analog-mapping": "opm_utility_scripts.channels.analog.mapping"},
}


class CLITestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.env = dict(os.environ, PYTHONPATH=str(REPO.parent), MPLBACKEND="Agg")

    def run_command(self, args, *, module="opm_utility_scripts.cli", console=False,
                    launcher=False, cwd=None):
        if console:
            command = [str(Path(sys.executable).parent / "opmutil")]
        elif launcher:
            command = [sys.executable, str(REPO / "run_hpi.py")]
        else:
            command = [sys.executable, "-m", module]
        result = subprocess.run([*command, *args], cwd=cwd or self.directory,
                                env=self.env, capture_output=True, text=True, timeout=90)
        self.assertNotIn("found in sys.modules", result.stderr, result.stderr)
        self.assertNotIn("may result in unpredictable behaviour", result.stderr, result.stderr)
        return result

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_parser_error(self, result):
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def make_fixture(self, path, packed="di1"):
        values = np.array([0, 1, 255, 256, 65535, 65536, 16777216, 0x12345678, 0xFFFFFFFF])
        info = mne.create_info(["ai1", "ai3", "ai5", "ai4", packed], 256,
                               ["misc", "misc", "misc", "misc", "stim"])
        raw = mne.io.RawArray(np.vstack([np.arange(len(values)) * (j + 1) / 1000
                                        for j in range(4)] + [values]), info, verbose="error")
        raw.save(path, fmt="double", overwrite=True, verbose="error")
        return raw

    def assert_recordings_equal(self, first, second):
        left = mne.io.read_raw_fif(first, preload=True, verbose="error")
        right = mne.io.read_raw_fif(second, preload=True, verbose="error")
        self.assertEqual(left.ch_names, right.ch_names)
        self.assertEqual(left.get_channel_types(), right.get_channel_types())
        self.assertEqual([ch["unit"] for ch in left.info["chs"]], [ch["unit"] for ch in right.info["chs"]])
        self.assertEqual(left.info["sfreq"], right.info["sfreq"])
        self.assertEqual(left.n_times, right.n_times)
        np.testing.assert_array_equal(left.get_data(), right.get_data())
        return left


class CLIHelpAndErrorTests(CLITestCase):
    def test_registry_is_exactly_the_two_grouped_families(self):
        self.assertEqual(set(cli._COMMANDS), set(OPERATIONS))
        for group, operations in OPERATIONS.items():
            self.assertEqual(set(cli._COMMANDS[group]), set(operations))
            for operation, module in operations.items():
                self.assertEqual(cli._COMMANDS[group][operation]["module"], module)

    def test_root_and_group_help_in_fresh_processes(self):
        result = self.run_command(["--help"])
        self.assert_success(result)
        for group in OPERATIONS:
            self.assertIn(group, result.stdout)
            result_group = self.run_command([group, "--help"])
            self.assert_success(result_group)
            for operation in OPERATIONS[group]:
                self.assertIn(operation, result_group.stdout)

    def test_each_operation_help_matches_direct_module_parser(self):
        flags = {"coregister": ["--data", "--sfreq", "--no-center-matching"],
                 "check": ["--hpi", "--detailed", "--allow-repeated-matches"],
                 "plot-hpi": ["--hpi-glob", "--pol-glob", "--localization-grid"],
                 "split-triggers": ["input_file", "--trigger-channel", "--output-file"],
                 "analog-rename": ["--file", "--newfile", "--map"],
                 "analog-mapping": ["--output"]}
        for group, operations in OPERATIONS.items():
            for operation, module in operations.items():
                with self.subTest(operation=operation):
                    grouped = self.run_command([group, operation, "--help"])
                    direct = self.run_command(["--help"], module=module)
                    self.assert_success(grouped)
                    self.assert_success(direct)
                    for flag in flags[operation]:
                        self.assertIn(flag, grouped.stdout)
                        self.assertIn(flag, direct.stdout)
                    # Program names may differ; the owning parser's description/options must not.
                    self.assertEqual(grouped.stdout[grouped.stdout.index("\n\n"):],
                                     direct.stdout[direct.stdout.index("\n\n"):])

    def test_version_for_console_and_module(self):
        for console in (False, True):
            with self.subTest(console=console):
                result = self.run_command(["--version"], console=console)
                self.assert_success(result)
                self.assertEqual(result.stdout.strip(), f"opmutil {cli._VERSION}")

    def test_console_help_and_group_error_matrix(self):
        for args in (["--help"], ["hpi", "--help"], ["channel", "--help"],
                     *[[group, operation, "--help"] for group, operations in OPERATIONS.items()
                       for operation in operations]):
            with self.subTest(args=args):
                self.assert_success(self.run_command(args, console=True))
        for args in ([], ["unknown"], ["hpi"], ["channel"], ["hpi", "unknown"], ["channel", "unknown"],
                     ["coregister"], ["check"], ["plot-hpi"]):
            with self.subTest(args=args):
                self.assert_parser_error(self.run_command(args, console=True))
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_missing_unknown_groups_operations_and_old_flat_migration(self):
        bad_args = [[], ["unknown"], ["hpi"], ["channel"],
                    ["hpi", "unknown"], ["channel", "unknown"],
                    ["channel", "coregister"], ["hpi", "analog-mapping"]]
        for args in bad_args:
            with self.subTest(args=args):
                self.assert_parser_error(self.run_command(args))
        for operation in OPERATIONS["hpi"]:
            with self.subTest(old=operation):
                result = self.run_command([operation, "--help"])
                self.assert_parser_error(result)
                self.assertIn(f"opmutil hpi {operation}", result.stderr)
                self.assertIn("moved", result.stderr)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_channel_argument_errors_do_not_create_files(self):
        for args in (["channel", "split-triggers"],
                     ["channel", "split-triggers", "--unknown"],
                     ["channel", "analog-rename", "--unknown"],
                     ["channel", "analog-mapping", "--output"],
                     ["channel", "analog-mapping", "--unknown"]):
            with self.subTest(args=args):
                self.assert_parser_error(self.run_command(args))
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_hpi_operation_parser_errors_fail_before_processing(self):
        for args in (["hpi", "coregister", "--unknown"],
                     ["hpi", "check", "--unknown"],
                     ["hpi", "plot-hpi"],
                     ["hpi", "coregister", "--localization-grid", "invalid"],
                     ["hpi", "check", "--no-center-matching", "--matching-strategy", "centroid_nearest"],
                     ["hpi", "plot-hpi", "--hpi-glob", "*.fif", "--freq", "40"]):
            with self.subTest(args=args):
                self.assert_parser_error(self.run_command(args))
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_mapping_invalid_destination_is_clear_parser_error(self):
        for destination in (self.directory, self.directory / "missing" / "mapping.json"):
            with self.subTest(destination=destination):
                result = self.run_command(["channel", "analog-mapping", "--output", str(destination)])
                self.assert_parser_error(result)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_source_launcher_both_groups_from_checkout_and_unrelated_cwd(self):
        for cwd in (REPO, self.directory):
            for args in (["hpi", "check", "--help"], ["channel", "split-triggers", "--help"]):
                with self.subTest(cwd=cwd, args=args):
                    self.assert_success(self.run_command(args, launcher=True, cwd=cwd))

    def test_removed_module_entry_points_fail_in_fresh_processes(self):
        for module in ("opm_utility_scripts.analog.mapping", "opm_utility_scripts.analog.rename",
                       "opm_utility_scripts.triggers"):
            with self.subTest(module=module):
                result = self.run_command(["--help"], module=module)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No module named", result.stderr)
        self.assertEqual(list(self.directory.iterdir()), [])


class CLIDispatchTests(unittest.TestCase):
    def test_all_dispatches_keep_runpy_forward_arguments_and_restore_argv(self):
        args = ["--literal=a b", "--option", "-12", "file with spaces.fif", "--", "tail"]
        for group, operations in OPERATIONS.items():
            for operation, module in operations.items():
                with self.subTest(operation=operation):
                    before = sys.argv
                    observed = []
                    def record(*call_args, **kwargs):
                        observed.append(sys.argv.copy())
                    with patch.object(cli.runpy, "run_module", side_effect=record) as run:
                        self.assertEqual(cli.main([group, operation, *args]), 0)
                    run.assert_called_once_with(module, run_name="__main__", alter_sys=True)
                    self.assertEqual(observed, [[f"opmutil {group} {operation}", *args]])
                    self.assertIs(sys.argv, before)

    def test_dispatch_restores_argv_on_system_exit_and_runtime_exception(self):
        for error in (SystemExit(2), RuntimeError("sentinel")):
            before = sys.argv
            with self.subTest(error=error), patch.object(cli.runpy, "run_module", side_effect=error), \
                    self.assertRaises(type(error)):
                cli.main(["hpi", "check", "--help"])
            self.assertIs(sys.argv, before)

    def test_main_none_reads_sys_argv_without_mutating_callers_list(self):
        argv = ["opmutil", "channel", "analog-mapping", "--output", "target.json"]
        with patch.object(sys, "argv", argv), patch.object(cli.runpy, "run_module"):
            self.assertEqual(cli.main(), 0)
            self.assertIs(sys.argv, argv)
            self.assertEqual(argv[-2:], ["--output", "target.json"])

    def parse_owner(self, operation, arguments):
        owner = importlib.import_module(OPERATIONS["hpi"][operation])
        if operation == "coregister":
            with patch.object(sys, "argv", ["direct", *arguments]):
                return vars(owner._parse_args())
        return vars(owner._parse_args(arguments))

    def test_hpi_parser_defaults_remain_owned_by_direct_parsers(self):
        common = dict(freq=33.0, gof=.95, reffile=None, bad_channel_policy="auto",
                      activation_window_s=2.0, localization_grid="fine", gof_comparison="inclusive",
                      matching_strategy=None, unique_matches=True, optimization="none")
        for operation in ("coregister", "check"):
            expected = self.parse_owner(operation, [])
            for key, value in common.items():
                self.assertEqual(expected[key], value)
            if operation == "coregister":
                for key, value in dict(data=None, hpi=None, pol=None, sfreq=1000,
                                       save=False, overwrite=False, plot=False, settings_json="").items():
                    self.assertEqual(expected[key], value)
            else:
                self.assertFalse(expected["detailed"])
                self.assertIsNone(expected["settings_json"])
            def dispatch(module, **kwargs):
                self.assertEqual(self.parse_owner(operation, sys.argv[1:]), expected)
            with patch.object(cli.runpy, "run_module", side_effect=dispatch):
                cli.main(["hpi", operation])

    def test_hpi_aliases_and_all_fit_options_match_direct_parser(self):
        common = ["-p", "pol with spaces.json", "-r", "reference_raw.fif", "--gof", ".8",
                  "--bad-channel-policy", "none", "--activation-window-s", "1.25",
                  "--localization-grid", "coarse", "--gof-comparison", "strict",
                  "--no-center-matching", "--allow-repeated-matches", "--optimization", "rigid",
                  "--settings-json", "output directory"]
        cases = {"coregister": ["-d", "one_raw.fif", "two raw.fif", "-H", "hpi_raw.fif",
                                 "-f", "41", "-s", "500", "--save", "--overwrite", "--plot"],
                 "check": ["-f", "hpi_raw.fif", "--freq", "41", "--detailed"]}
        for operation, specific in cases.items():
            args = [*specific, *common]
            expected = self.parse_owner(operation, args)
            self.assertEqual(expected["matching_strategy"], "coordinate_nearest")
            self.assertFalse(expected["unique_matches"])
            self.assertEqual(expected["freq"], 41)
            def dispatch(module, **kwargs):
                self.assertEqual(sys.argv[1:], args)
                self.assertEqual(self.parse_owner(operation, sys.argv[1:]), expected)
            with patch.object(cli.runpy, "run_module", side_effect=dispatch):
                cli.main(["hpi", operation, *args])

    def test_hpi_short_long_and_matching_aliases_have_identical_namespaces(self):
        cases = {
            "coregister": (["-d", "one", "two", "-H", "hpi", "-p", "pol", "-r", "ref", "-f", "40", "-s", "500"],
                           ["--data", "one", "two", "--hpi", "hpi", "--pol", "pol", "--reffile", "ref", "--freq", "40", "--sfreq", "500"]),
            "check": (["-f", "hpi", "-p", "pol", "-r", "ref"],
                      ["--hpi", "hpi", "--pol", "pol", "--reffile", "ref"]),
        }
        for operation, (short, long) in cases.items():
            with self.subTest(operation=operation):
                self.assertEqual(self.parse_owner(operation, short), self.parse_owner(operation, long))
                self.assertEqual(self.parse_owner(operation, ["--no-center-matching"]),
                                 self.parse_owner(operation, ["--matching-strategy", "coordinate_nearest"]))
                self.assertEqual(self.parse_owner(operation, ["--settings-json"])["settings_json"], "")

    def test_plot_hpi_parser_defaults_and_passthrough_without_processing(self):
        owner = importlib.import_module(OPERATIONS["hpi"]["plot-hpi"])
        original = argparse.ArgumentParser.parse_known_args
        captures = []
        class Parsed(Exception):
            pass
        def capture(parser, args=None, namespace=None):
            parsed, remainder = original(parser, args, namespace)
            captures.append((vars(parsed), remainder))
            raise Parsed
        args = ["--hpi-glob", "folder with spaces/**/*.fif", "--detailed", "--gof", ".8"]
        with patch.object(argparse.ArgumentParser, "parse_known_args", capture), self.assertRaises(Parsed):
            owner.main(args)
        expected = captures.pop()
        self.assertEqual(expected[0]["localization_grid"], "medium")
        self.assertIsNone(expected[0]["pol_glob"])
        self.assertEqual(expected[1], ["--detailed", "--gof", ".8"])
        def dispatch(module, **kwargs):
            with patch.object(argparse.ArgumentParser, "parse_known_args", capture), self.assertRaises(Parsed):
                owner.main(sys.argv[1:])
        with patch.object(cli.runpy, "run_module", side_effect=dispatch):
            cli.main(["hpi", "plot-hpi", *args])
        self.assertEqual(captures, [expected])


class CLIProcessingTests(CLITestCase):
    def test_mapping_console_module_and_launcher_match_resource_without_writes(self):
        resource = resources.files("opm_utility_scripts.channels.analog").joinpath("analog_channel_mapping.json")
        before = resource.read_bytes()
        outputs = []
        for route in ("console", "module", "launcher"):
            output = self.directory / f"{route}.json"
            if route == "module":
                result = self.run_command(["--output", str(output)], module=OPERATIONS["channel"]["analog-mapping"])
            else:
                result = self.run_command(["channel", "analog-mapping", "--output", str(output)],
                                          console=route == "console", launcher=route == "launcher")
            self.assert_success(result)
            outputs.append(json.loads(output.read_text()))
        self.assertEqual(outputs, [json.loads(before)] * 3)
        for console in (False, True):
            result = self.run_command(["channel", "analog-mapping"], console=console)
            self.assert_success(result)
            self.assertEqual(result.stdout, "")
        result = self.run_command([], module=OPERATIONS["channel"]["analog-mapping"])
        self.assert_success(result)
        self.assertEqual(result.stdout, "")
        self.assertEqual(resource.read_bytes(), before)
        self.assertEqual({p.name for p in self.directory.iterdir()}, {"console.json", "module.json", "launcher.json"})

    def test_trigger_console_and_module_custom_channel_outputs_match(self):
        source = self.directory / "input_raw.fif"
        original = self.make_fixture(source, packed="packed")
        console = self.directory / "console_raw.fif"
        module = self.directory / "module_raw.fif"
        self.assert_success(self.run_command(["channel", "split-triggers", str(source), "-t", "packed", "-o", str(console)], console=True))
        self.assert_success(self.run_command([str(source), "--trigger-channel", "packed", "--output-file", str(module)], module=OPERATIONS["channel"]["split-triggers"]))
        result = self.assert_recordings_equal(console, module)
        self.assertEqual(result.ch_names, original.ch_names + ["trig0", "trig1", "trig2", "trig3"])
        np.testing.assert_array_equal(result.get_data()[-4:, -1], [255] * 4)
        self.assertEqual(mne.io.read_raw_fif(source, verbose="error").ch_names, original.ch_names)
        # Existing outputs are intentionally overwritten, not rejected.
        self.assert_success(self.run_command(["channel", "split-triggers", str(source), "-t", "packed", "-o", str(console)], console=True))
        self.assert_recordings_equal(console, module)

    def test_trigger_default_channel_filename_and_missing_channel_no_output(self):
        source = self.directory / "default_raw.fif"
        self.make_fixture(source)
        self.assert_success(self.run_command(["channel", "split-triggers", str(source)], console=True))
        self.assertTrue((self.directory / "default_trig_raw.fif").is_file())
        output = self.directory / "must_not_exist_raw.fif"
        result = self.run_command(["channel", "split-triggers", str(source), "-t", "absent", "-o", str(output)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not found in dataset", result.stderr)
        self.assertFalse(output.exists())

    def test_rename_default_resource_console_module_save_reload(self):
        source = self.directory / "input_raw.fif"
        original = self.make_fixture(source)
        console = self.directory / "console_raw.fif"
        module = self.directory / "module_raw.fif"
        self.assert_success(self.run_command(["channel", "analog-rename", "--file", str(source), "--newfile", str(console)], console=True))
        self.assert_success(self.run_command(["--file", str(source), "--newfile", str(module)], module=OPERATIONS["channel"]["analog-rename"]))
        result = self.assert_recordings_equal(console, module)
        self.assertEqual(result.ch_names, ["Acc2X", "Acc2Z", "ECG", "ai4", "di1"])
        self.assertEqual(result.get_channel_types(), ["misc", "misc", "ecg", "misc", "stim"])
        self.assertEqual(mne.io.read_raw_fif(source, verbose="error").ch_names, original.ch_names)

    def test_rename_custom_mapping_console_and_module_default_overwrite(self):
        source_console = self.directory / "console_raw.fif"
        source_module = self.directory / "module_raw.fif"
        self.make_fixture(source_console)
        self.make_fixture(source_module)
        custom = self.directory / "custom.json"
        custom.write_text(json.dumps({"ai1": {"newname": "CUSTOM", "type": {
            "kind": int(FIFF.FIFFV_EOG_CH), "unit": int(FIFF.FIFF_UNIT_V)}}}))
        self.assert_success(self.run_command(["channel", "analog-rename", "--file", str(source_console), "--map", str(custom)], console=True))
        self.assert_success(self.run_command(["--file", str(source_module), "--map", str(custom)], module=OPERATIONS["channel"]["analog-rename"]))
        result = self.assert_recordings_equal(source_console, source_module)
        self.assertEqual(result.ch_names, ["CUSTOM", "ai3", "ai5", "ai4", "di1"])
        self.assertEqual(result.get_channel_types()[0], "eog")

    def test_rename_invalid_file_preserves_existing_error_behavior_no_outputs(self):
        output = self.directory / "must_not_exist_raw.fif"
        for args in (["channel", "analog-rename"],
                     ["channel", "analog-rename", "--file", str(self.directory / "missing_raw.fif"), "--newfile", str(output)]):
            with self.subTest(args=args):
                result = self.run_command(args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid or missing file path", result.stdout)
                self.assertFalse(output.exists())
        self.assertEqual(list(self.directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
