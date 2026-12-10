#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 10:08:52 2026

@author: christoph.pfeiffer
"""

import argparse
from pathlib import Path

import mne
import numpy as np


def split_trigger_channel(raw, trig_channel="di1"):
    """
    Split a 32-bit trigger channel into four 8-bit trigger channels.

    Parameters
    ----------
    raw : mne.io.Raw
        Input raw object.
    trig_channel : str
        Name of trigger channel containing the packed 32-bit trigger values.

    Returns
    -------
    raw_out : mne.io.Raw
        Copy of raw with four new trigger channels:
        trig0 = bits 0-7   (least significant bits)
        trig1 = bits 8-15
        trig2 = bits 16-23
        trig3 = bits 24-31 (most significant bits)
    """
    raw_out = raw.copy()

    if trig_channel not in raw.ch_names:
        raise ValueError(f"Trigger channel '{trig_channel}' not found in dataset.")

    trig_data = raw.get_data(picks=[trig_channel])[0]
    trig_data = trig_data.astype(np.uint32) # Ensure integer type before bit operations

    trig0 = (trig_data >> 0) & 0xFF
    trig1 = (trig_data >> 8) & 0xFF
    trig2 = (trig_data >> 16) & 0xFF
    trig3 = (trig_data >> 24) & 0xFF

    new_data = np.vstack([trig0, trig1, trig2, trig3]).astype(np.float64)

    info = mne.create_info(ch_names=["trig0", "trig1", "trig2", "trig3"],sfreq=raw.info["sfreq"],ch_types="stim")
    trig_raw = mne.io.RawArray(new_data, info)
    raw_out.add_channels([trig_raw], force_update_info=True)
    return raw_out

def default_output_name(input_file):
    """
    Create default output filename by inserting '_trig'
    before '_raw.fif'.
    """
    p = Path(input_file)
    if p.name.endswith("_raw.fif"):
        new_name = p.name[:-8] + "_trig_raw.fif"
    else:
        new_name = p.stem + "_trig.fif"
    return str(p.with_name(new_name))

def main(argv=None):
    parser = argparse.ArgumentParser(description="Split a 32-bit trigger channel into four 8-bit trigger channels.")

    parser.add_argument("input_file", help="Input FIF file")
    parser.add_argument("-o","--output-file", help="Output FIF file (default: adds '_trig' before '_raw.fif')")
    parser.add_argument("-t","--trigger-channel", default="di1", help="Name of input trigger channel (default: di1)")

    args = parser.parse_args(argv)

    output_file = (args.output_file if args.output_file is not None else default_output_name(args.input_file))

    print(f"Reading: {args.input_file}")
    raw = mne.io.read_raw_fif(args.input_file, preload=True)

    print(f"Splitting trigger channel: {args.trigger_channel}")
    raw_out = split_trigger_channel(raw, trig_channel=args.trigger_channel)

    print(f"Saving: {output_file}")
    raw_out.save(output_file, overwrite=True)

    print("Done.")


if __name__ == "__main__":
    main()
