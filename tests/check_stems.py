#!/usr/bin/env python3
"""Checks on finished stem folders.

  check_stems.py agree <folder A> <folder B> [--min-db 40]
      The same stems in both folders must match to at least this many dB.
      (Used to compare a Core ML run with a CPU run.)

  check_stems.py sum <folder> <input audio> [--tolerance 1e-4] [--expect a,b,c]
      The stems must add back up to the input, and (with --expect) be exactly the named ones.

Needs: numpy soundfile
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf


def load(folder):
    index = json.load(open(os.path.join(folder, "stems.json")))
    stems = {}
    for entry in index["stems"]:
        audio, _ = sf.read(os.path.join(folder, entry["file"]), dtype="float64", always_2d=True)
        stems[entry["name"]] = audio
    return index, stems


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="command", required=True)
agree = sub.add_parser("agree")
agree.add_argument("a")
agree.add_argument("b")
agree.add_argument("--min-db", type=float, default=40.0)
total = sub.add_parser("sum")
total.add_argument("folder")
total.add_argument("input")
total.add_argument("--tolerance", type=float, default=1e-4)
total.add_argument("--expect")
args = p.parse_args()

if args.command == "agree":
    _, first = load(args.a)
    _, second = load(args.b)
    if list(first) != list(second):
        sys.exit(f"FAILED: different stems: {list(first)} vs {list(second)}")

    worst = float("inf")
    for name in first:
        a, b = first[name], second[name]
        if a.shape != b.shape:
            sys.exit(f"FAILED: {name} has {a.shape} in one folder and {b.shape} in the other")
        level, noise = np.sqrt(np.mean(a**2)), np.sqrt(np.mean((a - b) ** 2))
        if level < 1e-4:
            print(f"{name:>10}: silent ({20 * np.log10(level + 1e-12):.0f} dB), not compared")
            continue
        db = float("inf") if noise == 0 else 20 * np.log10(level / noise)
        worst = min(worst, db)
        print(f"{name:>10}: agreement {db:.0f} dB, max difference {np.max(np.abs(a - b)):.2e}")

    if worst < args.min_db:
        sys.exit(f"FAILED: the two runs agree only to {worst:.0f} dB (need {args.min_db:.0f})")
    print(f"OK: the two runs agree to {worst:.0f} dB or better")

else:
    index, stems = load(args.folder)
    print(f"{index['model']}: {', '.join(stems)}")
    if args.expect and list(stems) != args.expect.split(","):
        sys.exit(f"FAILED: expected the stems {args.expect}")

    mix, rate = sf.read(args.input, dtype="float64", always_2d=True)
    if rate != index["sampleRate"]:
        sys.exit(f"FAILED: the input is at {rate} Hz but the stems are at {index['sampleRate']} Hz; use an input at the stems' rate")
    if mix.shape[1] == 1:
        mix = np.repeat(mix, 2, axis=1)

    summed = sum(stems.values())
    if summed.shape != mix.shape:
        sys.exit(f"FAILED: the stems have {summed.shape}, the input {mix.shape}")

    for name, audio in stems.items():
        print(f"{name:>10}: {20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-12):6.1f} dB RMS")

    difference = float(np.max(np.abs(summed - mix)))
    print(f"stems added together vs the input: max difference {difference:.2e}")
    if difference > args.tolerance:
        sys.exit("FAILED: the stems do not add up to the input")
    print("OK: the stems add up to the input")
