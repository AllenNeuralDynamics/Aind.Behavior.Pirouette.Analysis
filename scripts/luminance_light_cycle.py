"""Light/dark-cycle analysis of a min-max luminance trace.

Reads the luminance table written by ``luminance_merge.py`` /
``track_luminance.py`` (``<session>_luminance.parquet`` or ``.csv``; needs
``datetime_pacific``, ``harp_time`` and ``luminance_norm``), fits the adaptive
light-cycle model (see :mod:`pirouette_data.light_cycle_adaptive`) and writes, in
``--save-dir`` (``<stem>`` = input file name without extension):

* ``<stem>.png`` — luminance (top) and the model light state (bottom, black), with
  the equation in the title. This is the default luminance plot.
* ``<stem>.npy`` — float64 ``(N, 2)``: Harp time (s), min-max luminance.
* ``<stem>_light_state.npy`` — float64 ``(N, 3)``: Harp time (s), light state
  (0 = off, 1 = on, in between during a ramp), binary ``light_on`` (state >= 0.5).
  Same rows as the luminance ``.npy``.
* ``<stem>_ramps_on.png`` / ``_ramps_off.png`` — every lights-on / lights-off ramp
  (data and model, 5-minute ticks); ``<stem>_ramp_summary.png`` — ramp start time
  and duration per day.
* ``<stem>_ramp_events.csv`` — one row per ramp (start, duration, jump height j).
* ``<stem>_light_cycle.parquet`` / ``.json`` — per-sample model table and global fit
  parameters.

Usage
-----
    python scripts/luminance_light_cycle.py \\
        --input C:/results/luminance/<session>_luminance.parquet \\
        --save-dir C:/results/luminance
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pirouette_data import light_cycle as lc
from pirouette_data import light_cycle_adaptive as adaptive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True,
                   help="Luminance table (.parquet or .csv) with datetime_pacific.")
    p.add_argument("--save-dir", required=True, help="Output directory (created if missing).")
    p.add_argument("--column", default="luminance_norm",
                   help="Luminance column to fit (default luminance_norm).")
    p.add_argument("--knot-hours", type=float, default=lc.DEFAULT_KNOT_HOURS,
                   help="Spacing of the adaptive baseline knots (default 1 h).")
    p.add_argument("--gap-minutes", type=float, default=lc.DEFAULT_GAP_MINUTES,
                   help="Recording gaps longer than this start a new segment.")
    p.add_argument("--show", action="store_true", help="Also display the plots.")
    args = p.parse_args()

    src = Path(args.input)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(
        src, parse_dates=["datetime_pacific"])
    res = adaptive.save_light_cycle_outputs(
        df, args.save_dir, src.stem, column=args.column, knot_hours=args.knot_hours,
        gap_minutes=args.gap_minutes, show=args.show)
    print(adaptive.describe(res["fit"]))
    print(f"Wrote {src.stem}* to {args.save_dir}")


if __name__ == "__main__":
    main()
