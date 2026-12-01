"""Light/dark-cycle model for a luminance trace (room lights on = 1, off = 0).

Model
-----
For a luminance series ``y(t)`` (any scale; e.g. ``luminance_norm`` from
:mod:`pirouette_data.luminance`)::

    y(t) = b(t) + A(t) * s(t)

* ``s(t)`` in ``[0, 1]`` is the **light state**: 1 = lights on, 0 = lights off,
  values in between are the dimming ramps. It repeats every 24 h at fixed
  wall-clock (Pacific) times and is defined piecewise (``tod`` = minutes after
  local midnight, ``x = tod - shift``)::

      on ramp  (rising):  0                                   x <  t_on
                          j_on + (1 - j_on) * (x - t_on)/r_on t_on <= x < t_on + r_on
                          1                                   afterwards
      off ramp (falling): 1                                   x <  t_off
                          1 - (1 - j_off) * (x - t_off)/r_off t_off <= x < t_off + r_off
                          0                                   afterwards

  Each ramp is linear in time, but the lamps are only visible above a minimum
  drive level, so the *dark* end of every ramp is a small step (``j_on`` /
  ``j_off`` ~ 0.2) rather than a smooth start. The step is Gaussian-smoothed
  (``sig_step``) and the other (bright) corner is softened (``sig_on``,
  ``sig_off``), all in minutes.
* ``b(t)`` (the dark level / offset) and ``b(t) + A(t)`` (the light level) are
  **adaptive baselines**: piecewise-linear curves with a knot every
  ``knot_hours`` (default 6 h). They absorb slow changes in external light and
  camera response, so ``s(t)`` keeps its 0-1 meaning throughout a session.
* ``shift`` is a per-segment clock offset (minutes). A recording is split into
  segments at gaps longer than ``gap_minutes``; the first segment has shift 0.
  (In session 854393 the schedule moved by +4.0 min across one 12 h gap.)

What is shared across experiments: the ramp shape (``DEFAULT_SHAPE``). What is
fitted per experiment: ``t_on``, ``t_off``, the segment shifts and the baselines
(``fit_shape=True`` re-derives the shape as well).

``light_est = (y - b) / A`` is the data-derived light state (unclipped).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr

SHAPE_KEYS = ("r_on", "j_on", "r_off", "j_off", "sig_step", "sig_on", "sig_off")

#: Ramp shape fitted on session 854393 (57 days, TopCamera), minutes / fraction.
DEFAULT_SHAPE = {
    "r_on": 9.121, "j_on": 0.216,
    "r_off": 9.695, "j_off": 0.179,
    "sig_step": 0.636, "sig_on": 0.850, "sig_off": 1.331,
}
#: Default knot spacing of the adaptive baselines (hours).
DEFAULT_KNOT_HOURS = 1.0
#: Recording gaps longer than this start a new segment (minutes).
DEFAULT_GAP_MINUTES = 30.0


# ---------------------------------------------------------------------------
# Light-state profile
# ---------------------------------------------------------------------------
def _relu_soft(x: np.ndarray, sig: float) -> np.ndarray:
    sig = np.maximum(sig, 1e-6)  # scalar or per-sample array
    return x * ndtr(x / sig) + sig * np.exp(-0.5 * (x / sig) ** 2) / np.sqrt(2 * np.pi)


def _softramp(u: np.ndarray, sig: float) -> np.ndarray:
    """clip(u, 0, 1) with Gaussian-rounded corners (sig in the units of u)."""
    return _relu_soft(u, sig) - _relu_soft(u - 1.0, sig)


def light_profile(
    tod_min: np.ndarray, t_on: float, t_off: float, shape: dict[str, float] | None = None
) -> np.ndarray:
    """Light state ``s`` in ``[0, 1]`` for times of day in minutes (see module doc)."""
    sh = {**DEFAULT_SHAPE, **(shape or {})}
    x = np.asarray(tod_min, dtype="float64")
    on = ndtr((x - t_on) / sh["sig_step"]) * (
        sh["j_on"] + (1 - sh["j_on"]) * _softramp((x - t_on) / sh["r_on"], sh["sig_on"] / sh["r_on"])
    )
    off = ndtr(-(x - (t_off + sh["r_off"])) / sh["sig_step"]) * (
        1 - (1 - sh["j_off"]) * _softramp((x - t_off) / sh["r_off"], sh["sig_off"] / sh["r_off"])
    )
    return on * off


def time_of_day_minutes(times: pd.DatetimeIndex) -> np.ndarray:
    """Minutes after local midnight (use tz-aware Pacific timestamps)."""
    t = pd.DatetimeIndex(times)
    return (t.hour * 60 + t.minute + t.second / 60 + t.microsecond / 6e7).to_numpy(float)


def segment_ids(minutes: np.ndarray, gap_minutes: float = DEFAULT_GAP_MINUTES) -> np.ndarray:
    """Segment index per sample; a new segment starts after a gap > *gap_minutes*."""
    return np.concatenate([[0], np.cumsum(np.diff(minutes) > gap_minutes)]).astype(int)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class LightCycleFit:
    """Fitted light-cycle model (see module docstring)."""

    t_on: float
    t_off: float
    shape: dict[str, float]
    shifts: list[float]  # per segment, first is 0
    knot_hours: float
    gap_minutes: float
    rmse: float
    lo_knots: np.ndarray = field(repr=False)  # b at each knot
    hi_knots: np.ndarray = field(repr=False)  # b + A at each knot
    start: pd.Timestamp | None = None  # time of knot 0

    def to_json(self) -> dict:
        d = asdict(self)
        d["lo_knots"] = self.lo_knots.tolist()
        d["hi_knots"] = self.hi_knots.tolist()
        d["start"] = None if self.start is None else self.start.isoformat()
        return d

    def evaluate(self, times: pd.DatetimeIndex) -> pd.DataFrame:
        """``light_state``, ``baseline`` (b), ``amplitude`` (A), ``shift_min`` at *times*."""
        t = pd.DatetimeIndex(times)
        minutes = (t - self.start).total_seconds().to_numpy() / 60.0
        seg = segment_ids(minutes, self.gap_minutes)
        shift = np.asarray(self.shifts)[np.minimum(seg, len(self.shifts) - 1)]
        s = light_profile(time_of_day_minutes(t) - shift, self.t_on, self.t_off, self.shape)
        step = self.knot_hours * 60.0
        lo = np.interp(minutes, np.arange(len(self.lo_knots)) * step, self.lo_knots)
        hi = np.interp(minutes, np.arange(len(self.hi_knots)) * step, self.hi_knots)
        return pd.DataFrame(
            {"light_state": s, "baseline": lo, "amplitude": hi - lo, "shift_min": shift},
            index=t,
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _hat(minutes: np.ndarray, step: float) -> sp.csr_matrix:
    x = minutes / step
    j = np.floor(x).astype(int)
    f = x - j
    k = int(j.max()) + 2
    n = len(minutes)
    rows = np.repeat(np.arange(n), 2)
    cols = np.stack([j, j + 1], 1).ravel()
    vals = np.stack([1 - f, f], 1).ravel()
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, k))


def _fit_baselines(y, s, phi, lam=1e-6):
    """Least squares for ``y = lo(t) (1 - s) + hi(t) s`` with hat-basis lo / hi."""
    k = phi.shape[1]
    x = sp.hstack([sp.diags(1 - s) @ phi, sp.diags(s) @ phi]).tocsr()
    xtx = (x.T @ x).tocsc()
    d = sp.diags([np.ones(k - 1), -np.ones(k - 1)], [0, 1], shape=(k - 1, k))
    pen = sp.block_diag([d.T @ d, d.T @ d])  # keeps knots with no data finite
    scale = xtx.diagonal().mean()
    a = (xtx + lam * scale * pen + 1e-9 * scale * sp.eye(2 * k)).tocsc()
    c = spsolve(a, x.T @ y)
    return c[:k], c[k:]


def initial_edges(tod_min: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Rough ``(t_on, t_off)`` from the median daily profile (1-min bins)."""
    b = np.floor(tod_min).astype(int) % 1440
    prof = pd.Series(y).groupby(b).median().reindex(range(1440)).interpolate(limit_direction="both")
    sm = prof.rolling(5, center=True, min_periods=1).median().to_numpy()
    d = np.roll(sm, -6) - sm  # change over 6 min
    return float(np.argmax(d)) - 1.0, float(np.argmin(d)) - 1.0


def fit_light_cycle(
    times: pd.DatetimeIndex,
    y: np.ndarray,
    shape: dict[str, float] | None = None,
    fit_shape: bool = False,
    knot_hours: float = DEFAULT_KNOT_HOURS,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    segment_shifts: bool = True,
    rounds: int = 6,
    t_on0: float | None = None,
    t_off0: float | None = None,
) -> LightCycleFit:
    """Fit the light-cycle model to a luminance series.

    Parameters
    ----------
    times:
        Sample times (tz-aware, local/Pacific; the lights follow wall-clock time).
    y:
        Luminance at those times (any scale).
    shape:
        Ramp shape (default :data:`DEFAULT_SHAPE`); starting point if *fit_shape*.
    fit_shape:
        Also fit the ramp shape (slower; ``False`` reuses the shared shape).
    knot_hours:
        Spacing of the adaptive baseline knots.
    gap_minutes, segment_shifts:
        Gaps longer than this split the recording; each later segment gets its
        own clock shift when *segment_shifts* is true.
    rounds:
        Alternations between baseline (linear) and timing/shape (nonlinear) fits.
    t_on0, t_off0:
        Optional starting times (min after midnight); estimated if omitted.
    """
    times = pd.DatetimeIndex(times)
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(y)
    times, y = times[ok], y[ok]
    order = np.argsort(times.asi8, kind="stable")
    times, y = times[order], y[order]
    start = times[0]
    minutes = (times - start).total_seconds().to_numpy() / 60.0
    tod = time_of_day_minutes(times)
    seg = segment_ids(minutes, gap_minutes)
    nseg = int(seg.max()) + 1
    phi = _hat(minutes, knot_hours * 60.0)

    g_on, g_off = initial_edges(tod, y)
    sh0 = {**DEFAULT_SHAPE, **(shape or {})}
    # t_on / t_off are the jump / ramp-start times; the folded-profile estimate
    # points at the ramp middle, so back off by about half a ramp.
    t_on = t_on0 if t_on0 is not None else g_on - sh0["r_on"] / 2
    t_off = t_off0 if t_off0 is not None else g_off - sh0["r_off"] / 2
    n_shift = nseg - 1 if (segment_shifts and nseg > 1) else 0
    p = np.concatenate([[t_on, t_off], [sh0[k] for k in SHAPE_KEYS], np.zeros(n_shift)])
    n_core = 2 + len(SHAPE_KEYS)
    free = np.ones(len(p), bool)
    if not fit_shape:
        free[2:n_core] = False
    lb = np.full(len(p), -np.inf)
    ub = np.full(len(p), np.inf)
    lb[2:n_core] = [2, 0, 2, 0, 0.02, 0.02, 0.02]  # r_on j_on r_off j_off sigmas
    ub[2:n_core] = [30, 0.6, 30, 0.6, 6, 6, 6]

    def state(q):
        shape_q = dict(zip(SHAPE_KEYS, q[2:n_core]))
        sh = np.concatenate([[0.0], q[n_core:]])[seg] if n_shift else 0.0
        return light_profile(tod - sh, q[0], q[1], shape_q)

    for _ in range(rounds):
        s = state(p)
        lo, hi = _fit_baselines(y, s, phi)
        lo_t, hi_t = phi @ lo, phi @ hi
        win = (np.abs(tod - p[0]) < 60) | (np.abs(tod - p[1]) < 60)

        def resid(q, win=win, lo_t=lo_t, hi_t=hi_t):
            full = p.copy()
            full[free] = q
            s_w = light_profile(
                tod[win] - (np.concatenate([[0.0], full[n_core:]])[seg[win]] if n_shift else 0.0),
                full[0], full[1], dict(zip(SHAPE_KEYS, full[2:n_core])),
            )
            return lo_t[win] + (hi_t[win] - lo_t[win]) * s_w - y[win]

        res = least_squares(
            resid, p[free], x_scale=np.maximum(np.abs(p[free]), 1.0),
            bounds=(lb[free], ub[free]),
        )
        p[free] = res.x

    s = state(p)
    lo, hi = _fit_baselines(y, s, phi)
    yhat = (phi @ lo) * (1 - s) + (phi @ hi) * s
    return LightCycleFit(
        t_on=float(p[0]), t_off=float(p[1]),
        shape={k: float(v) for k, v in zip(SHAPE_KEYS, p[2:n_core])},
        shifts=[0.0] + [float(v) for v in p[n_core:]] if n_shift else [0.0],
        knot_hours=knot_hours, gap_minutes=gap_minutes,
        rmse=float(np.sqrt(np.mean((yhat - y) ** 2))),
        lo_knots=lo, hi_knots=hi, start=start,
    )


def light_cycle_table(fit: LightCycleFit, times: pd.DatetimeIndex, y: np.ndarray) -> pd.DataFrame:
    """Per-sample model outputs plus ``light_est = (y - b) / A`` (unclipped)."""
    out = fit.evaluate(times)
    out["y"] = np.asarray(y, dtype="float64")
    out["light_est"] = (out["y"] - out["baseline"]) / out["amplitude"]
    out["model"] = out["baseline"] + out["amplitude"] * out["light_state"]
    return out


def save_light_cycle(fit: LightCycleFit, path: str | Path) -> None:
    """Write the fitted parameters (and baseline knots) to a JSON file."""
    Path(path).write_text(json.dumps(fit.to_json(), indent=2))


def plot_light_cycle(
    table: pd.DataFrame, fit: LightCycleFit, path: str | Path, zoom_days: float = 3.0,
    show: bool = False,
) -> None:
    """Full-recording overview, a zoom on *zoom_days* days, and the baselines."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    tz = table.index.tz
    mid = table.index[len(table) // 2].normalize()
    zoom = table[(table.index >= mid) & (table.index < mid + pd.Timedelta(days=zoom_days))]
    fig, ax = plt.subplots(3, 1, figsize=(12, 10))
    ax[0].plot(table.index, table["y"], color="0.6", lw=0.4, label="data")
    ax[0].plot(table.index, table["baseline"], color="tab:blue", lw=1, label="b(t)")
    ax[0].plot(table.index, table["baseline"] + table["amplitude"], color="tab:red", lw=1,
               label="b(t) + A(t)")
    ax[0].set_title(f"Data and adaptive baselines (RMSE {fit.rmse:.4f})")
    ax[0].legend(loc="upper right", ncol=3)
    ax[1].plot(zoom.index, zoom["y"], color="0.6", lw=0.6, label="data")
    ax[1].plot(zoom.index, zoom["model"], color="black", lw=1.0, label="model")
    ax[1].set_title(f"Zoom: {zoom_days:g} days")
    ax[1].legend(loc="upper right", ncol=2)
    ax[2].plot(zoom.index, zoom["light_est"], color="0.6", lw=0.6, label="light_est = (y - b)/A")
    ax[2].plot(zoom.index, zoom["light_state"], color="black", lw=1.2, label="light_state s(t)")
    ax[2].set_ylim(-0.15, 1.15)
    ax[2].set_ylabel("light state (1 = on, 0 = off)")
    ax[2].legend(loc="upper right", ncol=2)
    for a in ax:
        loc = mdates.AutoDateLocator(tz=tz)
        a.xaxis.set_major_locator(loc)
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, tz=tz))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def plot_edges(table: pd.DataFrame, fit: LightCycleFit, path: str | Path, show: bool = False) -> None:
    """Data aligned to the two ramps (mean +/- sd over days) against the model.

    Use this to check the ramp shape on a new experiment.
    """
    import matplotlib.pyplot as plt

    tod = time_of_day_minutes(table.index) - table["shift_min"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, name, t0, r in (
        (ax[0], "lights on", fit.t_on, fit.shape["r_on"]),
        (ax[1], "lights off", fit.t_off, fit.shape["r_off"]),
    ):
        rel = tod - t0
        w = (rel > -8) & (rel < r + 10)
        g = pd.Series(table["light_est"].to_numpy()[w]).groupby(np.floor(rel[w] * 3) / 3).agg(["mean", "std"])
        a.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color="k", alpha=0.12, lw=0)
        a.plot(g.index, g["mean"], "k.", ms=4, label="data (mean over days)")
        u = np.linspace(-8, r + 10, 600)
        a.plot(u, light_profile(u + t0, fit.t_on, fit.t_off, fit.shape), color="tab:red", label="model")
        a.set_title(f"{name}: ramp start {t0:.1f} min after midnight")
        a.set_xlabel("minutes since ramp start")
        a.set_ylabel("(y - b) / A")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
