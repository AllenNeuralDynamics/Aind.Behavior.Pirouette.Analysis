"""Fit the light/dark-cycle model to a luminance trace (lights on = 1, off = 0).

Reads the table written by ``track_luminance.py`` / ``luminance_merge.py``
(``<session>_luminance.parquet`` or ``.csv``, needing
``datetime_pacific`` and the luminance column) and fits
``y(t) = b(t) + A(t) * s(t)``; see :mod:`pirouette_data.light_cycle` for the
equations. The ramp shape is shared across experiments by default; ``--fit-shape``
re-derives it. Per experiment it fits the on/off times, per-segment clock shifts
(segments are split at recording gaps) and the adaptive baselines b(t), b+A(t).

Outputs in ``--save-dir`` (``<stem>`` = input file name without extension):

* ``<stem>_light_cycle.npy`` — float64 ``(N, 3)``: Harp time (s), model light
  state ``s`` in [0, 1], data-derived light estimate ``(y - b) / A``.
* ``<stem>_light_cycle.parquet`` — per-sample table (state, baseline, amplitude,
  light_est, model, y).
* ``<stem>_light_cycle.json`` — fitted parameters and baseline knots.
* ``<stem>_light_cycle.png`` / ``<stem>_light_cycle_edges.png`` — fit overview and
  ramp-shape check.

Usage
-----
    python scripts/fit_light_cycle.py \\
        --input C:/results/luminance_minmax/<session>_luminance.parquet \\
        --save-dir C:/results/light_cycle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pirouette_data import light_cycle as lc
from pirouette_data import light_cycle_adaptive as adaptive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True,
                   help="Luminance table (.parquet or .csv) with datetime_pacific.")
    p.add_argument("--save-dir", required=True, help="Output directory (created if missing).")
    p.add_argument("--column", default="luminance_norm",
                   help="Luminance column to fit (any scale; default luminance_norm).")
    p.add_argument("--knot-hours", type=float, default=lc.DEFAULT_KNOT_HOURS,
                   help="Spacing of the adaptive baseline knots (smaller = more flexible).")
    p.add_argument("--gap-minutes", type=float, default=lc.DEFAULT_GAP_MINUTES,
                   help="Recording gaps longer than this start a new segment.")
    p.add_argument("--fixed-ramps", action="store_true",
                   help="Use one shared ramp shape for every day instead of fitting each "
                        "ramp's start and duration (adaptive ramps are the default).")
    p.add_argument("--no-segment-shifts", action="store_true",
                   help="Do not fit a per-segment clock shift.")
    p.add_argument("--fit-shape", action="store_true",
                   help="Also fit the ramp shape (default: use the shared shape).")
    p.add_argument("--show", action="store_true", help="Also display the plots.")
    args = p.parse_args()

    src = Path(args.input)
    df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(
        src, parse_dates=["datetime_pacific"])
    times = pd.DatetimeIndex(df["datetime_pacific"])
    y = df[args.column].to_numpy(dtype="float64")

    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{src.stem}_light_cycle"
    harp = df["harp_time"].to_numpy(dtype="float64")

    if not args.fixed_ramps:
        res = adaptive.save_light_cycle_outputs(
            df, out, src.stem, column=args.column, knot_hours=args.knot_hours,
            gap_minutes=args.gap_minutes, show=args.show)
        print(adaptive.describe(res["fit"]))
        print(f"Wrote {src.stem}* to {out} (see scripts/luminance_light_cycle.py)")
        return

    fit = lc.fit_light_cycle(
        times, y, fit_shape=args.fit_shape, knot_hours=args.knot_hours,
        gap_minutes=args.gap_minutes, segment_shifts=not args.no_segment_shifts,
    )
    table = lc.light_cycle_table(fit, times, y)

    np.save(out / f"{stem}.npy",
            np.column_stack([harp, table["light_state"], table["light_est"]]))
    table.to_parquet(out / f"{stem}.parquet")
    lc.save_light_cycle(fit, out / f"{stem}.json")
    lc.plot_light_cycle(table, fit, out / f"{stem}.png", show=args.show)
    lc.plot_edges(table, fit, out / f"{stem}_edges.png", show=args.show)

    print(f"RMSE {fit.rmse:.4f}; lights-on ramp starts {fit.t_on:.2f} min, off ramp "
          f"starts {fit.t_off:.2f} min after local midnight; segment shifts "
          f"{np.round(fit.shifts, 2).tolist()}")
    print(f"Wrote {stem}.* to {out}")


if __name__ == "__main__":
    main()
