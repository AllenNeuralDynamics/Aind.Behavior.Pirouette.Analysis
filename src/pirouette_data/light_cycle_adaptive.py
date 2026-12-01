"""Adaptive (per-ramp) light-cycle model: every lights-on / lights-off ramp gets
its own start time and duration, fitted from the data.

Builds on :mod:`pirouette_data.light_cycle`. Model::

    y(t) = b(t) + A(t) * s(t)

``b(t)`` (dark level) and ``b(t) + A(t)`` (light level) are piecewise-linear
baselines with a knot every ``knot_hours`` (default 1 h). ``s(t)`` is 0 when the
lights are off, 1 when on, and passes through a linear ramp in between; here each
ramp has its own start ``t0`` and duration ``r`` (see :func:`fit_adaptive_ramps`).
``light_on = s >= 0.5`` is the binary on/off indicator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pirouette_data.light_cycle import (
    DEFAULT_GAP_MINUTES,
    DEFAULT_KNOT_HOURS,
    LightCycleFit,
    _fit_baselines,
    _hat,
    fit_light_cycle,
    light_profile,
    save_light_cycle,
    time_of_day_minutes,
)

#: Half-width (min) of the data window around each ramp used to fit it.
EVENT_WINDOW_MIN = 30.0
#: Minimum fraction of expected samples in a ramp window for the ramp to be fitted.
MIN_EVENT_COVERAGE = 0.7


@dataclass
class AdaptiveLightCycle:
    """Result of :func:`fit_adaptive_ramps`.

    ``table`` has per-sample ``y``, ``light_state`` (0 off, 1 on, in between
    during a ramp), ``light_on`` (``light_state >= 0.5``), ``baseline`` (b),
    ``amplitude`` (A), ``light_est`` and ``model``. ``events`` has one row per
    lights-on / lights-off ramp (``start_min`` / ``end_min`` are minutes after
    local midnight, ``duration_min`` is the ramp length).
    """

    base: LightCycleFit
    table: pd.DataFrame
    events: pd.DataFrame
    rmse: float


def _single_edge(x, edge: str, t0: float, r: float, j: float, shape: dict) -> np.ndarray:
    """Light state around a single ramp (the other ramp is pushed far away)."""
    shp = {**shape, f"r_{edge}": r, f"j_{edge}": j}
    return light_profile(x, t0, 1e5, shp) if edge == "on" else light_profile(x, -1e5, t0, shp)


def _clock(m: float) -> str:
    sec = int(round(m * 60))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def fit_adaptive_ramps(
    times: pd.DatetimeIndex,
    y: np.ndarray,
    knot_hours: float = DEFAULT_KNOT_HOURS,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    shape: dict[str, float] | None = None,
    rounds: int = 3,
    window: float = EVENT_WINDOW_MIN,
    min_coverage: float = MIN_EVENT_COVERAGE,
    adaptive_jump: bool = True,
) -> AdaptiveLightCycle:
    """Light-cycle fit in which every ramp has its own start time and duration.

    First :func:`fit_light_cycle` (shared ramp shape, per-segment clock shifts)
    gives the nominal edge times and the baselines. Then, *rounds* times: (1) each
    lights-on / lights-off ramp is fitted separately (start ``t0`` and duration
    ``r``, and with *adaptive_jump* the jump height ``j``) in a +/- *window* min
    window with the baselines held fixed, and (2) the baselines are refitted given
    the resulting light state. Only the corner softness stays shared. Ramps with
    too little data (recording gaps) keep their nominal start and the shared
    duration and jump (``fitted`` is False in ``events``).
    """
    times = pd.DatetimeIndex(times)
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(y)
    times, y = times[ok], y[ok]
    order = np.argsort(times.asi8, kind="stable")
    times, y = times[order], y[order]

    base = fit_light_cycle(times, y, shape=shape, knot_hours=knot_hours,
                           gap_minutes=gap_minutes)
    ev0 = base.evaluate(times)
    minutes = (times - base.start).total_seconds().to_numpy() / 60.0
    phi = _hat(minutes, knot_hours * 60.0)
    tod = time_of_day_minutes(times)
    codes, days = pd.factorize(times.normalize())
    nd = len(days)
    bnd = np.searchsorted(codes, np.arange(nd + 1))
    sh = base.shape
    dt = float(np.median(np.diff(minutes)))
    shift_d = np.array([np.median(ev0["shift_min"].to_numpy()[a:b])
                        for a, b in zip(bnd[:-1], bnd[1:])])
    nom = {"on": base.t_on + shift_d, "off": base.t_off + shift_d}
    t0 = {e: nom[e].copy() for e in nom}
    rr = {e: np.full(nd, sh[f"r_{e}"]) for e in nom}
    jj = {e: np.full(nd, sh[f"j_{e}"]) for e in nom}
    fitted = {e: np.zeros(nd, bool) for e in nom}
    ev_rmse = {e: np.full(nd, np.nan) for e in nom}
    ev_n = {e: np.zeros(nd, int) for e in nom}
    lo = ev0["baseline"].to_numpy()
    hi = lo + ev0["amplitude"].to_numpy()

    for _ in range(rounds):
        for e in ("on", "off"):
            re = sh[f"r_{e}"]
            n_exp = (re + 2 * window) / dt
            for d in range(nd):
                a, b = bnd[d], bnd[d + 1]
                x = tod[a:b]
                w = (x > nom[e][d] - window) & (x < nom[e][d] + re + window)
                fitted[e][d] = False
                t0[e][d], rr[e][d], jj[e][d] = nom[e][d], re, sh[f"j_{e}"]
                if w.sum() < min_coverage * n_exp or np.diff(x[w]).max(initial=0) > 3.0:
                    continue
                xs, ys, lw, hw = x[w], y[a:b][w], lo[a:b][w], hi[a:b][w]

                j0 = sh[f"j_{e}"]

                def resid(q, xs=xs, ys=ys, lw=lw, hw=hw, e=e, j0=j0):
                    j = q[2] if adaptive_jump else j0
                    return lw + (hw - lw) * _single_edge(xs, e, q[0], q[1], j, sh) - ys

                res = least_squares(
                    resid, [nom[e][d], re, j0],
                    bounds=([nom[e][d] - 15, 2.0, 0.0],
                            [nom[e][d] + 15, 40.0, 0.6 if adaptive_jump else j0 + 1e-9]),
                )
                t0[e][d], rr[e][d] = res.x[:2]
                jj[e][d] = res.x[2] if adaptive_jump else j0
                fitted[e][d] = True
                ev_rmse[e][d] = float(np.sqrt(np.mean(res.fun ** 2)))
                ev_n[e][d] = int(w.sum())
        s = light_profile(
            tod, t0["on"][codes], t0["off"][codes],
            {**sh, "r_on": rr["on"][codes], "r_off": rr["off"][codes],
             "j_on": jj["on"][codes], "j_off": jj["off"][codes]},
        )
        lo_k, hi_k = _fit_baselines(y, s, phi)
        lo, hi = phi @ lo_k, phi @ hi_k

    yhat = lo * (1 - s) + hi * s
    table = pd.DataFrame(
        {"y": y, "light_state": s, "light_on": (s >= 0.5).astype(np.int8),
         "baseline": lo, "amplitude": hi - lo, "light_est": (y - lo) / (hi - lo),
         "model": yhat},
        index=times,
    )
    rows = []
    for e in ("on", "off"):
        for d in range(nd):
            rows.append({
                "date": days[d].date(), "edge": e, "day_code": d, "fitted": bool(fitted[e][d]),
                "start_min": t0[e][d], "duration_min": rr[e][d], "jump": jj[e][d], "end_min": t0[e][d] + rr[e][d],
                "start_clock": _clock(t0[e][d]), "nominal_start_min": nom[e][d],
                "rmse": ev_rmse[e][d], "n": ev_n[e][d],
            })
    events = pd.DataFrame(rows).sort_values(
        ["edge", "date"], ascending=[False, True]).reset_index(drop=True)
    return AdaptiveLightCycle(base, table, events, float(np.sqrt(np.mean((yhat - y) ** 2))))


def plot_ramps(ad: AdaptiveLightCycle, edge: str, path, ncols: int = 8,
               pre: float = 15.0, post: float = 30.0, show: bool = False) -> None:
    """One panel per ramp (``edge`` = "on" or "off"): data (gray) and model (red).

    All panels share the x axis (minutes relative to the median ramp start, ticks
    every 5 min) so ramp timing and length can be compared by eye. Dotted lines
    mark each ramp's fitted start and end; the title gives date, start time and
    duration.
    """
    import matplotlib.pyplot as plt

    tab = ad.table
    ev = ad.events[ad.events["edge"] == edge].reset_index(drop=True)
    tod = time_of_day_minutes(tab.index)
    codes = pd.factorize(tab.index.normalize())[0]
    bnd = np.searchsorted(codes, np.arange(codes.max() + 2))
    est, st = tab["light_est"].to_numpy(), tab["light_state"].to_numpy()
    ref = float(np.nanmedian(ev.loc[ev["fitted"], "start_min"]))
    n = len(ev)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.0 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, ev.itertuples()):
        a, b = bnd[r.day_code], bnd[r.day_code + 1]
        x = tod[a:b] - ref
        m = (x > -pre) & (x < post)
        ax.plot(x[m], est[a:b][m], ".", color="0.65", ms=1.5)
        ax.plot(x[m], st[a:b][m], color="red", lw=1.0)
        if r.fitted:
            for v in (r.start_min - ref, r.end_min - ref):
                ax.axvline(v, color="k", ls=":", lw=0.6)
            ax.set_title(f"{r.date:%b %d} {r.start_clock[:5]}\nr={r.duration_min:.1f} min  j={r.jump:.2f}",
                         fontsize=7)
        else:
            ax.set_title(f"{r.date:%b %d} (no data)", fontsize=7.5, color="0.5")
        ax.set_xlim(-pre, post)
        ax.set_ylim(-0.4, 1.5)
        ax.set_xticks(np.arange(-15, post + 1, 5))
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, lw=0.4)
    for ax in axes[n:]:
        ax.axis("off")
    hh, mm = divmod(int(round(ref)), 60)
    fig.supxlabel(f"minutes relative to {hh:02d}:{mm:02d} (ticks every 5 min)")
    fig.supylabel("(y - b) / A   (gray data, red model)")
    fig.suptitle(f"Lights-{edge} ramps: every day", y=0.998)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    if show:
        plt.show()
    plt.close(fig)


def plot_ramp_summary(ad: AdaptiveLightCycle, path, show: bool = False) -> None:
    """Fitted ramp start time (clock) and duration for every day, on and off."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    for j, e in enumerate(("on", "off")):
        ev = ad.events[(ad.events["edge"] == e) & ad.events["fitted"]]
        d = pd.to_datetime(ev["date"])
        ax[0, j].plot(d, ev["start_min"] / 60, "k.-", lw=0.5)
        ax[0, j].set_title(f"lights {e}: ramp start (clock hour)")
        ax[1, j].plot(d, ev["duration_min"], "r.-", lw=0.5)
        ax[1, j].set_title(f"lights {e}: ramp duration (min)")
        ax[1, j].set_ylim(0, None)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)


def plot_luminance_and_state(ad: AdaptiveLightCycle, path, show: bool = False) -> None:
    """Top: the luminance trace. Bottom: the model light state (black, 1 = on,
    0 = off). Recording gaps are broken and shaded salmon; the equation is in the title."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    t = ad.table
    idx = t.index
    sec = idx.asi8 / 1e9
    gaps = np.where(np.diff(sec) > 10 * np.median(np.diff(sec)))[0]
    pts = np.asarray(idx.to_pydatetime(), dtype=object)
    x = np.insert(pts, gaps + 1, pts[gaps])

    def brk(v):
        return np.insert(np.asarray(v, dtype=float), gaps + 1, np.nan)

    fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    ax[0].plot(x, brk(t["y"]), color="black", lw=0.4)
    ax[0].set_ylabel("min-max normalized luminance")
    ax[0].set_title("Min-max normalized luminance")
    ax[1].plot(x, brk(t["light_state"]), color="black", lw=0.75)
    ax[1].set_ylabel("light state s (1 = on, 0 = off)")
    ax[1].set_ylim(-0.1, 1.1)
    ax[1].set_title(
        r"$y(t)=b(t)+A(t)\,s(t)$" "\n"
        r"$s=0$ (lights off);   $s=1$ (lights on);   "
        r"ramp on: $s=j_{on}+(1-j_{on})\,\frac{x-t_0}{r}$;   "
        r"ramp off: $s=1-(1-j_{off})\,\frac{x-t_0}{r}$",
        fontsize=11,
    )
    for a in ax:
        for g in gaps:
            a.axvspan(idx[g], idx[g + 1], facecolor="salmon", edgecolor="salmon",
                      alpha=0.5, lw=1.0, zorder=0)
        loc = mdates.AutoDateLocator(tz=idx.tz)
        a.xaxis.set_major_locator(loc)
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, tz=idx.tz))
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def describe(ad: AdaptiveLightCycle) -> str:
    """One-line-per-edge summary of the fitted ramps."""
    ev = ad.events[ad.events["fitted"]]
    lines = []
    for e in ("on", "off"):
        d = ev[ev["edge"] == e]
        lines.append(
            f"lights {e}: {len(d)} ramps fitted, duration {d['duration_min'].mean():.2f} +/- "
            f"{d['duration_min'].std():.2f} min; jump j {d['jump'].mean():.3f} +/- "
            f"{d['jump'].std():.3f}")
    lines.append(f"RMSE {ad.rmse:.4f}")
    return "\n".join(lines)


def save_light_cycle_outputs(
    df: pd.DataFrame,
    save_dir,
    stem: str,
    column: str = "luminance_norm",
    knot_hours: float = DEFAULT_KNOT_HOURS,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    show: bool = False,
) -> dict:
    """Fit the adaptive light-cycle model to a luminance table and write everything.

    *df* needs ``datetime_pacific``, ``harp_time`` and *column* (a luminance table
    from :mod:`pirouette_data.luminance`). Rows are sorted by time and non-finite
    luminance rows dropped; all arrays below share those rows. Written to
    *save_dir* (``stem`` = file name stem):

    * ``<stem>.npy`` — float64 ``(N, 2)``: Harp time (s), min-max luminance.
    * ``<stem>_light_state.npy`` — float64 ``(N, 3)``: Harp time (s), light state
      (0 off, 1 on, in between during a ramp), binary ``light_on`` (state >= 0.5).
    * ``<stem>.png`` — luminance (top) and model light state (bottom): the default
      luminance plot.
    * ``<stem>_ramps_on.png`` / ``_ramps_off.png`` / ``_ramp_summary.png`` — every
      ramp, and ramp start / duration per day.
    * ``<stem>_ramp_events.csv`` (one row per ramp), ``<stem>_light_cycle.parquet``
      (per-sample table) and ``<stem>_light_cycle.json`` (global fit parameters).

    Returns the paths keyed by short names, plus ``"fit"`` (the result object).
    """
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    times = pd.DatetimeIndex(df["datetime_pacific"])
    y = df[column].to_numpy(dtype="float64")
    harp = df["harp_time"].to_numpy(dtype="float64")
    ad = fit_adaptive_ramps(times, y, knot_hours=knot_hours, gap_minutes=gap_minutes)
    ok = np.isfinite(y)
    harp_s = harp[ok][np.argsort(times[ok].asi8, kind="stable")]
    t = ad.table
    paths = {
        "luminance_npy": out / f"{stem}.npy",
        "state_npy": out / f"{stem}_light_state.npy",
        "plot": out / f"{stem}.png",
        "ramps_on": out / f"{stem}_ramps_on.png",
        "ramps_off": out / f"{stem}_ramps_off.png",
        "ramp_summary": out / f"{stem}_ramp_summary.png",
        "events": out / f"{stem}_ramp_events.csv",
        "table": out / f"{stem}_light_cycle.parquet",
        "params": out / f"{stem}_light_cycle.json",
    }
    np.save(paths["luminance_npy"], np.column_stack([harp_s, t["y"].to_numpy()]))
    np.save(paths["state_npy"], np.column_stack([harp_s, t["light_state"], t["light_on"]]))
    plot_luminance_and_state(ad, paths["plot"], show=show)
    plot_ramps(ad, "on", paths["ramps_on"], show=show)
    plot_ramps(ad, "off", paths["ramps_off"], show=show)
    plot_ramp_summary(ad, paths["ramp_summary"], show=show)
    ad.events.to_csv(paths["events"], index=False)
    t.to_parquet(paths["table"])
    save_light_cycle(ad.base, paths["params"])
    return {**paths, "fit": ad}
