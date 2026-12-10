"""Headless channel-processing regressions; all recordings are synthetic."""

import contextlib
from importlib import resources
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import mne
from mne._fiff.constants import FIFF
import numpy as np

import opm_utility_scripts as package
from opm_utility_scripts import channels
from opm_utility_scripts.channels import core, triggers
from opm_utility_scripts.channels.analog import mapping, rename


REPO = Path(__file__).resolve().parents[1]
HELPERS = ("find_zero_location_channels", "get_hpi_output_channels", "pick_low_noise_meg_chs")


def make_raw(names, data, types="misc", sfreq=256.0):
    return mne.io.RawArray(np.asarray(data, dtype=float),
                           mne.create_info(names, sfreq, types), verbose="error")


class ImportContractTests(unittest.TestCase):
    def test_channel_main_none_uses_sys_argv_and_has_no_data_side_effects(self):
        for module in (triggers, mapping, rename):
            with self.subTest(module=module.__name__), patch.object(sys, "argv", [module.__name__, "--help"]), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
                module.main()
            self.assertEqual(caught.exception.code, 0)

    def test_public_helpers_are_canonical_objects(self):
        for name in HELPERS:
            with self.subTest(name=name):
                self.assertIs(getattr(channels, name), getattr(core, name))
                self.assertIs(getattr(package, name), getattr(core, name))

    def test_root_analog_exports_are_canonical_objects(self):
        self.assertIs(package.generate_analog_channel_mapping, mapping.generate_analog_channel_mapping)
        self.assertIs(package.rename_channels, rename.rename_channels)
        with self.assertRaises(AttributeError):
            getattr(package, "not_a_public_helper")

    def test_fresh_imports_are_lazy_and_checkout_owned(self):
        script = r'''
import importlib, pathlib, sys
import opm_utility_scripts as p
assert pathlib.Path(p.__file__).resolve().parent == pathlib.Path(sys.argv[1])
assert 'mne' not in sys.modules
assert 'opm_utility_scripts.channels.core' not in sys.modules
assert 'opm_utility_scripts.channels.analog.mapping' not in sys.modules
assert 'opm_utility_scripts.channels.analog.rename' not in sys.modules
import opm_utility_scripts.channels as c
from opm_utility_scripts.channels import core
for name in ('find_zero_location_channels', 'get_hpi_output_channels', 'pick_low_noise_meg_chs'):
    assert getattr(c, name) is getattr(core, name) is getattr(p, name)
assert 'opm_utility_scripts.channels.triggers' not in sys.modules
import opm_utility_scripts.channels.analog
assert 'opm_utility_scripts.channels.analog.mapping' not in sys.modules
assert 'opm_utility_scripts.channels.analog.rename' not in sys.modules
for name, mod in [('generate_analog_channel_mapping', 'mapping'), ('rename_channels', 'rename')]:
    value = getattr(p, name)
    assert value is getattr(importlib.import_module('opm_utility_scripts.channels.analog.' + mod), name)
    assert getattr(p, name) is value
# An ignored source cache/empty old directory can remain a namespace package;
# clean-wheel tests own the stronger assertion that even analog is absent.
for old in ('opm_utility_scripts.analog.mapping',
            'opm_utility_scripts.analog.rename', 'opm_utility_scripts.triggers'):
    try:
        importlib.import_module(old)
    except ModuleNotFoundError as exc:
        assert old == exc.name or old.startswith(exc.name + '.')
    else:
        raise AssertionError('obsolete import still available: ' + old)
assert not any(n == 'vtk' or n.startswith(('vtk.', 'vtkmodules', 'PyQt', 'PySide')) for n in sys.modules)
assert 'opm_utility_scripts.viz' not in sys.modules
'''
        env = dict(os.environ, PYTHONPATH=str(REPO.parent), MPLBACKEND="Agg")
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run([sys.executable, "-c", script, str(REPO)], cwd=cwd,
                                    env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("RuntimeWarning", result.stderr)


class ChannelHelperTests(unittest.TestCase):
    def test_zero_locations_nonfinite_box_threshold_and_meg_selection(self):
        names = ["origin", "box", "nan", "inf", "valid", "grad", "misc", "bad"]
        info = mne.create_info(names, 256, ["mag"] * 5 + ["grad", "misc", "mag"])
        locations = [(0, 0, 0), (.0009, .0009, .0009), (np.nan, .1, .2),
                     (.1, np.inf, .2), (.0011, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]
        for ch, loc in zip(info["chs"], locations):
            ch["loc"][:3] = loc
        info["bads"] = ["bad"]
        actual = core.find_zero_location_channels(info)
        np.testing.assert_array_equal(actual, ["origin", "box", "nan", "inf"])
        self.assertEqual(actual.dtype.kind, "U")

    def test_deprecated_tolerance_warns_and_does_not_change_selection(self):
        info = mne.create_info(["zero", "valid"], 256, "mag")
        info["chs"][0]["loc"][:3] = 0
        info["chs"][1]["loc"][:3] = (.01, 0, 0)
        expected = core.find_zero_location_channels(info)
        for tolerance in (0, .02, 100):
            with self.subTest(tolerance=tolerance), self.assertWarnsRegex(DeprecationWarning, "has no effect"):
                np.testing.assert_array_equal(core.find_zero_location_channels(info, tolerance), expected)

    def test_zero_locations_empty_result_preserves_current_float_dtype(self):
        info = mne.create_info(["valid"], 256, "mag")
        info["chs"][0]["loc"][:3] = (.1, .1, .1)
        result = core.find_zero_location_channels(info)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.dtype, np.dtype(float))

    def test_hpi_overlapping_names_flat_and_non_misc_signals(self):
        t = np.arange(2048) / 256
        wave = np.sin(2 * np.pi * 33 * t)
        raw = make_raw(["hpiout11", "megout", "hpiout1", "flatout", "other", "tinyout"],
                       [wave, wave, 2 * wave, np.ones_like(t), wave, wave * 1e-13],
                       ["misc", "mag", "misc", "misc", "misc", "misc"])
        original = raw.get_data().copy()
        names, indices = core.get_hpi_output_channels(raw)
        self.assertEqual(names, ["hpiout11", "hpiout1"])
        np.testing.assert_array_equal(indices, [0, 2])
        self.assertEqual(indices.dtype, np.dtype(np.int64))
        np.testing.assert_array_equal(raw.get_data(), original)

    def test_hpi_all_flat_returns_empty_int64_indices(self):
        raw = make_raw(["hpiout1", "other"], np.zeros((2, 2048)))
        names, indices = core.get_hpi_output_channels(raw)
        self.assertEqual(names, [])
        self.assertEqual(indices.shape, (0,))
        self.assertEqual(indices.dtype, np.dtype(np.int64))

    def test_low_noise_helper_returns_noisy_names_not_quiet_names(self):
        raw = make_raw(["quiet1", "ignored", "quiet2", "noisy"], np.ones((4, 256)),
                       ["mag", "misc", "mag", "mag"])
        psd = np.asarray([[1., 1., 1.], [1., 1., 1.], [100., 100., 100.]])
        with patch.object(core.sig, "welch", return_value=(np.array([0, 50, 200]), psd)), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            result = core.pick_low_noise_meg_chs(raw, n_std=1, fmax=150)
        self.assertEqual(result, ["noisy"])
        self.assertIn("Discarding 1 noisy channels: noisy", output.getvalue())
        self.assertEqual(raw.ch_names, ["quiet1", "ignored", "quiet2", "noisy"])
        np.testing.assert_array_equal(raw.get_data(), np.ones((4, 256)))

    def test_low_noise_equal_noise_is_currently_all_noisy(self):
        raw = make_raw(["a", "b"], np.zeros((2, 256)), "mag")
        with patch.object(core.sig, "welch", return_value=(np.array([0, 50]), np.ones((2, 2)))), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(core.pick_low_noise_meg_chs(raw), ["a", "b"])


class AnalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.raw = make_raw(["ai1", "ai3", "ai5", "ai6", "ai8", "ai4", "untouched"],
                            np.arange(7 * 128).reshape(7, 128) / 1000)

    def test_generated_mapping_equals_canonical_resource(self):
        bundled = resources.files("opm_utility_scripts.channels.analog").joinpath("analog_channel_mapping.json")
        self.assertEqual(mapping.generate_analog_channel_mapping(), json.loads(bundled.read_text()))
        self.assertNotIn("ai4", mapping.generate_analog_channel_mapping())
        self.assertNotIn("ai12", mapping.generate_analog_channel_mapping())

    def test_default_mapping_assigns_names_kinds_units_and_preserves_input(self):
        original = self.raw.get_data().copy()
        generated = mapping.generate_analog_channel_mapping()
        result = rename.rename_channels(self.raw, generated)
        self.assertIsNot(result, self.raw)
        self.assertEqual(result.ch_names, ["Acc2X", "Acc2Z", "ECG", "EOG1", "RESP", "ai4", "untouched"])
        for old, ch in zip(self.raw.ch_names, result.info["chs"]):
            with self.subTest(channel=old):
                if old in generated:
                    self.assertEqual(ch["kind"], generated[old]["type"]["kind"])
                    self.assertEqual(ch["unit"], generated[old]["type"]["unit"])
                else:
                    self.assertEqual(ch["kind"], FIFF.FIFFV_MISC_CH)
        self.assertEqual(self.raw.ch_names[0], "ai1")
        np.testing.assert_array_equal(result.get_data(), original)
        np.testing.assert_array_equal(self.raw.get_data(), original)

    def test_custom_json_mapping_missing_type_and_absent_channels(self):
        custom = {"ai1": {"newname": "EMG", "type": {"kind": int(FIFF.FIFFV_EMG_CH), "unit": int(FIFF.FIFF_UNIT_V)}},
                  "ai3": {"newname": "legacy", "tptypeye": {}},
                  "not_present": {"newname": "unused", "type": {"kind": 999, "unit": 999}}}
        path = self.directory / "custom.json"
        path.write_text(json.dumps(custom))
        result = rename.rename_channels(self.raw, str(path))
        self.assertEqual(result.ch_names[:2], ["EMG", "legacy"])
        self.assertEqual(result.info["chs"][0]["kind"], FIFF.FIFFV_EMG_CH)
        self.assertEqual(result.info["chs"][1]["kind"], self.raw.info["chs"][1]["kind"])
        self.assertEqual(result.info["chs"][1]["unit"], self.raw.info["chs"][1]["unit"])
        self.assertNotIn("unused", result.ch_names)

    def test_save_reload_metadata_and_overwrite(self):
        source = self.directory / "input_raw.fif"
        output = self.directory / "output_raw.fif"
        self.raw.save(source, overwrite=True, verbose="error")
        for _ in range(2):
            result = rename.rename_channels(str(source), mapping.generate_analog_channel_mapping(), str(output))
            loaded = mne.io.read_raw_fif(output, preload=True, verbose="error")
            self.assertEqual(loaded.ch_names, result.ch_names)
            self.assertEqual(loaded.get_channel_types(), result.get_channel_types())
            self.assertEqual([ch["unit"] for ch in loaded.info["chs"]], [ch["unit"] for ch in result.info["chs"]])
            np.testing.assert_allclose(loaded.get_data(), result.get_data(), rtol=1e-6)
        self.assertEqual(mne.io.read_raw_fif(source, verbose="error").ch_names, self.raw.ch_names)

    def test_invalid_inputs_and_mapping_fail_explicitly(self):
        for invalid in (None, 1, Path("input_raw.fif")):
            with self.subTest(value=invalid), self.assertRaises(TypeError):
                rename.rename_channels(invalid, {})
        with self.assertRaises(FileNotFoundError):
            rename.rename_channels(self.raw, str(self.directory / "missing.json"))
        path = self.directory / "invalid.json"
        path.write_text("not json")
        with self.assertRaises(json.JSONDecodeError):
            rename.rename_channels(self.raw, str(path))
        with self.assertRaises(KeyError):
            rename.rename_channels(self.raw, {"ai1": {"type": {}}})

    def test_mapping_main_returns_mapping_and_only_writes_with_output(self):
        resource = resources.files("opm_utility_scripts.channels.analog").joinpath("analog_channel_mapping.json")
        before = resource.read_bytes()
        with patch.object(Path, 'open') as open_file, contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = mapping.main([])
        open_file.assert_not_called()
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(result, mapping.generate_analog_channel_mapping())
        self.assertEqual(list(self.directory.iterdir()), [])
        output = self.directory / "mapping.json"
        self.assertEqual(mapping.main(["--output", str(output)]), result)
        self.assertEqual(json.loads(output.read_text()), mapping.generate_analog_channel_mapping())
        self.assertEqual(resource.read_bytes(), before)

    def test_mapping_main_rejects_bundled_resource_and_symlink(self):
        resource = resources.files("opm_utility_scripts.channels.analog").joinpath("analog_channel_mapping.json")
        before = resource.read_bytes()
        link = self.directory / "resource-link.json"
        link.symlink_to(str(resource))
        for destination in (str(resource), str(link)):
            with self.subTest(destination=destination), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as caught:
                mapping.main(["--output", destination])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(resource.read_bytes(), before)

    def test_rename_main_default_mapping_and_default_overwrite(self):
        source = self.directory / "overwrite_raw.fif"
        self.raw.save(source, overwrite=True, verbose="error")
        rename.main(["--file", str(source)])
        loaded = mne.io.read_raw_fif(source, preload=True, verbose="error")
        self.assertEqual(loaded.ch_names[:5], ["Acc2X", "Acc2Z", "ECG", "EOG1", "RESP"])
        np.testing.assert_allclose(loaded.get_data(), self.raw.get_data(), rtol=1e-6)


class TriggerTests(unittest.TestCase):
    VALUES = np.array([0, 1, 255, 256, 65535, 65536, 16777215, 16777216,
                       0x12345678, 0xFFFFFFFF], dtype=np.uint32)

    def packed_raw(self, channel="di1"):
        return make_raw(["original", channel], [np.arange(len(self.VALUES)), self.VALUES], ["misc", "stim"])

    def test_byte_boundaries_mixed_maximum_order_and_metadata(self):
        raw = self.packed_raw()
        original = raw.get_data().copy()
        result = triggers.split_trigger_channel(raw)
        self.assertIsNot(raw, result)
        self.assertEqual(result.ch_names, ["original", "di1", "trig0", "trig1", "trig2", "trig3"])
        self.assertEqual(result.get_channel_types(), ["misc", "stim"] + ["stim"] * 4)
        expected = np.vstack([(self.VALUES >> shift) & 255 for shift in (0, 8, 16, 24)])
        np.testing.assert_array_equal(result.get_data()[2:], expected)
        self.assertEqual(result.get_data().dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(result.get_data()[:2], original)
        np.testing.assert_array_equal(raw.get_data(), original)
        self.assertEqual(raw.ch_names, ["original", "di1"])
        self.assertEqual(result.n_times, raw.n_times)
        self.assertEqual(result.info["sfreq"], raw.info["sfreq"])

    def test_custom_channel_and_missing_channel(self):
        raw = self.packed_raw("packed")
        with self.assertRaisesRegex(ValueError, "'di1'.*not found"):
            triggers.split_trigger_channel(raw)
        result = triggers.split_trigger_channel(raw, trig_channel="packed")
        np.testing.assert_array_equal(result.get_data(picks=["trig3"])[0], (self.VALUES >> 24) & 255)

    def test_default_output_filename(self):
        for source, expected in (("recording_raw.fif", "recording_trig_raw.fif"),
                                 ("folder/recording_raw.fif", "folder/recording_trig_raw.fif"),
                                 ("recording.fif", "recording_trig.fif"),
                                 ("recording_raw.fif.gz", "recording_raw.fif_trig.fif")):
            with self.subTest(source=source):
                self.assertEqual(triggers.default_output_name(source), expected)

    def test_fif_roundtrip_and_main_argv_default_and_custom_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input_raw.fif"
            # Double precision is necessary to preserve all uint32 bits in the fixture.
            self.packed_raw("packed").save(source, fmt="double", overwrite=True, verbose="error")
            triggers.main([str(source), "-t", "packed"])
            default = Path(triggers.default_output_name(source))
            custom = Path(temp) / "custom_raw.fif"
            triggers.main([str(source), "--trigger-channel", "packed", "--output-file", str(custom)])
            for output in (default, custom):
                loaded = mne.io.read_raw_fif(output, preload=True, verbose="error")
                expected = triggers.split_trigger_channel(self.packed_raw("packed"), "packed")
                self.assertEqual(loaded.ch_names, expected.ch_names)
                np.testing.assert_array_equal(loaded.get_data()[2:], expected.get_data()[2:])
                self.assertEqual(loaded.get_channel_types()[-4:], ["stim"] * 4)
                self.assertEqual(loaded.n_times, expected.n_times)

    def test_fractional_and_negative_values_characterize_uint32_cast(self):
        # Fractions truncate. Negative/out-of-range/nonfinite conversion is not
        # validated and depends on NumPy/platform; preserve native cast semantics.
        raw = make_raw(["di1"], [[1.9, -1., 256.9]], "stim")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            native = raw.get_data()[0].astype(np.uint32)
            result = triggers.split_trigger_channel(raw)
        np.testing.assert_array_equal(result.get_data()[1:],
                                      np.vstack([(native >> shift) & 255 for shift in (0, 8, 16, 24)]))
        np.testing.assert_array_equal(result.get_data()[1:, [0, 2]], [[1, 0], [0, 1], [0, 0], [0, 0]])

    def test_nonfinite_and_out_of_range_triggers_are_not_validated(self):
        raw = make_raw(["di1"], [[np.nan, np.inf, -np.inf, 2. ** 32, 2. ** 33]], "stim")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            native = raw.get_data()[0].astype(np.uint32)
            result = triggers.split_trigger_channel(raw)
        np.testing.assert_array_equal(result.get_data()[1:],
                                      np.vstack([(native >> shift) & 255 for shift in (0, 8, 16, 24)]))

    def test_default_single_precision_fif_loses_packed_uint32_low_bits(self):
        # Existing save defaults are intentionally unchanged. This is why the
        # full-width CLI fixtures above explicitly use fmt="double" on input.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "single_raw.fif"
            original = self.packed_raw()
            original.save(path, overwrite=True, verbose="error")
            loaded = mne.io.read_raw_fif(path, preload=True, verbose="error")
            self.assertEqual(original.get_data(picks=["di1"])[0, -1], 0xFFFFFFFF)
            self.assertEqual(loaded.get_data(picks=["di1"])[0, -1], 2. ** 32)
            self.assertNotEqual(loaded.get_data(picks=["di1"])[0, -1],
                                original.get_data(picks=["di1"])[0, -1])

    def test_existing_split_names_are_unsupported_and_leave_input_intact(self):
        raw = make_raw(["di1", "trig0"], np.zeros((2, 10)), "stim")
        with self.assertRaises(ValueError):
            triggers.split_trigger_channel(raw)
        self.assertEqual(raw.ch_names, ["di1", "trig0"])


if __name__ == "__main__":
    unittest.main()
