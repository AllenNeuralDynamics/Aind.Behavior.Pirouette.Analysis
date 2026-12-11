"""Nose pokes and odor delivery from the Delphi controller (Harp device 1409).

The mouse breaks an IR beam in the odor port; the controller's state machine
registers a poke once the beam has been broken for the minimum poke time and opens
the final valve, which sends the charged odor line to the port until the beam is
released (or the maximum delivery time). Every event below is a hardware Harp
timestamp from the controller's register files
``behavior/DelphiController/DelphiController_<address>_<hour>.bin``, read with
the Aeon API's Harp reader (as ``delphi_data.ingestion`` does):

=================  =======  ===================================================
Register           Address  Used for
=================  =======  ===================================================
``ValveState``     32       valve bitmask (16 bits): final valve, charged odor
``PokeState``      61       1 = poke registered (the poke time)
``RawPokeState``   62       beam broken (1) / released (0): the poke duration
heartbeat          8        Harp core timestamp-second event, 1 Hz while the
                            controller logs: its gaps are outages
=================  =======  ===================================================

The application addresses are the same in every Delphi controller firmware
(0.1.0 to 1.0.0, see delphi-data's ``resources/delphi_controller_firmware_versions``);
8 is a Harp core register.

Fluidics versions
-----------------
The bit layout of ``ValveState`` depends on the fluidics (firmware ``config.h``):

* **v1**: valve 0 final valve, valve 1 vacuum, odor valves from valve 2.
* **v2**: valves 0-2 proportional valves, valve 3 final valve, odor valves from
  valve 4.

Valves are numbered by their bit in ``ValveState`` (0-based), the numbering of
the odor mapping (``"<valve>_<odor name>"``).

Events
------
* **Poke** (one per ``PokeState`` = 1): its time; the duration of the beam break
  around it; the final valve's open time for this poke (its first opening at or
  after the poke time, before the next poke, with an odor valve open); and the
  odor valve open at that moment. A poke with no such opening delivered no odor
  (valve -1, name ``"none"``).
* **Odor change**: the first poke that delivers a different odor than the poke
  delivering before it (pokes without a delivery skipped), as in delphi-data
  (``poke_metrics.odor_change_events``): when the mouse first got the new odor.
  A rule change in the control software reaches the port later: the next poke
  still delivers the odor already charged, the controller then charges the new
  one (its odor valve opens, the final valve stays closed), and the poke after
  that delivers it. The controller starts in a default state (v1: valve 6) and
  charges the first odor within a second; never delivered, so not a change.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEVICE = "DelphiController"
#: Heartbeat: the Harp core's timestamp-second register (8), an event every second
#: while the controller is logging; its gaps are the controller's outages
REGISTERS = {"ValveState": 32, "PokeState": 61, "RawPokeState": 62, "Heartbeat": 8}
HEARTBEAT_PERIOD_S = 1.0
#: Heartbeat gaps longer than this (s) are outages
DEFAULT_OUTAGE_GAP_S = 10.0
#: ValveState is a U16: one bit per valve, 0-15
NUM_VALVES = 16


@dataclass(frozen=True)
class FluidicsLayout:
    name: str
    final_valve: int  # bit of the final valve in ValveState
    odor_valve_start: int  # first odor valve bit; every bit from here up is an odor valve


FLUIDICS = {
    "v1": FluidicsLayout("v1", final_valve=0, odor_valve_start=2),
    "v2": FluidicsLayout("v2", final_valve=3, odor_valve_start=4),
}
EXPERIMENT_TYPES = ("seinfeld", "bonhoeffer", "oddball")
#: Experiments without poke analyses
SKIP_EXPERIMENTS = ("seinfeld",)
DEFAULT_FLUIDICS = "v1"
DEFAULT_EXPERIMENT = "bonhoeffer"
#: Causal exponential decay time constant of the poke rate (s). Chosen on
#: 842456 (Bonhoeffer, ~80 pokes/day): pokes come in bouts separated by ~5-10 min
#: (the inter-bout mode of the inter-poke intervals), so tau = 10 min still decays
#: to ~0 between the bouts of one active period; 20 min bridges them, and its rate
#: agrees best with hourly poke counts (r = 0.79 vs 0.73 at 10 min).
DEFAULT_TAU_S = 1200.0
#: Spacing of the poke-rate grid (s)
DEFAULT_RATE_STEP_S = 10.0
NO_ODOR = -1


# ── Parameters ───────────────────────────────────────────────────────────────
_MAPPING_SPLIT = re.compile(r"\s*,\s*(?=[\"']?\s*\d+\s*_)")


def parse_odor_mapping(value) -> dict[int, str]:
    """Valve -> odor name from ``"3_cis-3-hexenol, 4_pinene"`` (quotes optional) or a dict.

    Entries are split at commas followed by ``<valve>_``, so names may contain
    commas (``"5_2,3-butanedione"``).
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return {int(k): str(v).strip() for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return {}
    mapping = {}
    for entry in _MAPPING_SPLIT.split(text):
        entry = entry.strip().strip("\"'").strip()
        if not entry:
            continue
        m = re.fullmatch(r"(\d+)\s*_\s*(.+)", entry)
        if m is None:
            raise ValueError(f"odor mapping entry {entry!r} is not '<valve>_<odor name>'")
        valve, name = int(m.group(1)), m.group(2).strip()
        if valve in mapping and mapping[valve] != name:
            raise ValueError(f"odor mapping names valve {valve} twice ({mapping[valve]!r}, {name!r})")
        mapping[valve] = name
    return mapping


def _choice(params: dict, key: str, choices, default: str) -> str:
    value = params.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    value = str(value).strip().lower()
    if value not in choices:
        raise ValueError(f"poke {key} must be one of {list(choices)}, got {value!r}")
    return value


def poke_params(params: dict) -> dict:
    """The poke modality's parameters, checked and with defaults."""
    tau = params.get("tau_s")
    tau = DEFAULT_TAU_S if tau in (None, "") else float(tau)
    step = params.get("rate_step_s")
    step = DEFAULT_RATE_STEP_S if step in (None, "") else float(step)
    if not tau > 0 or not step > 0:
        raise ValueError(f"poke tau_s and rate_step_s must be > 0, got {tau}, {step}")
    gap = params.get("outage_gap_s")
    gap = DEFAULT_OUTAGE_GAP_S if gap in (None, "") else float(gap)
    if not gap > HEARTBEAT_PERIOD_S:
        raise ValueError(f"poke outage_gap_s must be > {HEARTBEAT_PERIOD_S:g} (the heartbeat period), got {gap}")
    p = {
        "fluidics_version": _choice(params, "fluidics_version", FLUIDICS, DEFAULT_FLUIDICS),
        "experiment_type": _choice(params, "experiment_type", EXPERIMENT_TYPES, DEFAULT_EXPERIMENT),
        "odor_mapping": parse_odor_mapping(params.get("odor_mapping")),
        "tau_s": tau,
        "rate_step_s": step,
        "outage_gap_s": gap,
    }
    layout = FLUIDICS[p["fluidics_version"]]
    bad = sorted(v for v in p["odor_mapping"] if not layout.odor_valve_start <= v < NUM_VALVES)
    if bad:
        raise ValueError(f"odor mapping valves {bad} are not odor valves with fluidics {layout.name} "
                         f"(odor valves {layout.odor_valve_start}-{NUM_VALVES - 1} of the 16-bit ValveState)")
    return p


def odor_name(valves, mapping: dict[int, str]) -> str:
    """Name of one valve, or of several joined by '+'; unmapped valves are 'valve<N>'."""
    valves = [valves] if np.isscalar(valves) else list(valves)
    if not valves or valves == [NO_ODOR]:
        return "none"
    return "+".join(mapping.get(int(v), f"valve{int(v)}") for v in valves)


# ── Register files ───────────────────────────────────────────────────────────
_FILE_RE = re.compile(rf"{DEVICE}_(\d+)_\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}-\d{{2}}-\d{{2}}\.bin$")


def list_register_files(device_dir: str, s3_client=None) -> dict[str, list[str]]:
    """{register name: [sources]} of the poke registers in a DelphiController folder.

    *device_dir* is a local folder or an ``s3://`` URI. Empty when the folder does
    not exist (or has none of the registers).
    """
    from pathlib import Path

    addresses = {a: n for n, a in REGISTERS.items()}
    found: dict[str, list[str]] = {n: [] for n in REGISTERS}
    device_dir = str(device_dir).rstrip("/")
    if device_dir.startswith("s3://"):
        from pirouette_data.ingestion import _parse_s3_uri, get_s3_client

        bucket, prefix = _parse_s3_uri(device_dir)
        client = s3_client or get_s3_client()
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{prefix}/{DEVICE}_"):
            for obj in page.get("Contents", []):
                m = _FILE_RE.search(obj["Key"])
                if m and int(m.group(1)) in addresses and obj["Size"] > 0:
                    found[addresses[int(m.group(1))]].append(f"s3://{bucket}/{obj['Key']}")
    elif Path(device_dir).is_dir():
        for p in Path(device_dir).glob(f"{DEVICE}_*.bin"):
            m = _FILE_RE.search(p.name)
            if m and int(m.group(1)) in addresses and p.stat().st_size > 0:
                found[addresses[int(m.group(1))]].append(str(p))
    return {n: sorted(s) for n, s in found.items() if s}


def read_register(sources, name: str, s3_client=None, workers: int = 8) -> pd.DataFrame:
    """One register's events from its hourly files: columns ``t`` (Harp s) and ``value``.

    Each file is read with the Aeon API's Harp reader (hardware timestamps), from
    its bytes for S3 sources.
    """
    from swc.aeon.io import reader

    rdr = reader.Harp(f"{DEVICE}_{REGISTERS[name]}_*", columns=[name])

    def one(source: str) -> pd.DataFrame:
        if source.startswith("s3://"):
            from pirouette_data.ingestion import _parse_s3_uri

            bucket, key = _parse_s3_uri(source)
            df = rdr.read(s3_client.get_object(Bucket=bucket, Key=key)["Body"].read())
        else:
            df = rdr.read(source)
        return pd.DataFrame({"t": np.asarray(df.index, dtype="float64"),
                             "value": df[name].to_numpy().astype("int64")})

    if not sources:
        return pd.DataFrame({"t": np.zeros(0), "value": np.zeros(0, dtype="int64")})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(one, sources))
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("t", kind="stable").reset_index(drop=True)


# ── Events ───────────────────────────────────────────────────────────────────
def odor_valves_of(mask: np.ndarray, layout: FluidicsLayout) -> np.ndarray:
    """The odor-valve bits of ValveState masks (shifted down to bit 0)."""
    return np.asarray(mask, dtype="int64") >> layout.odor_valve_start


def _take(values: np.ndarray, idx: np.ndarray, fill=np.nan) -> np.ndarray:
    """values[idx] as float, *fill* where idx is out of range (or values is empty)."""
    idx = np.asarray(idx)
    ok = (idx >= 0) & (idx < len(values))
    out = np.full(idx.shape, fill, dtype="float64")
    out[ok] = values[idx[ok]]
    return out


def _valves(odor_bits: int, layout: FluidicsLayout) -> list[int]:
    """Odor valves (ValveState bits, 0-15) set in shifted odor bits."""
    return [layout.odor_valve_start + b for b in range(NUM_VALVES - layout.odor_valve_start)
            if odor_bits >> b & 1]


def extract_pokes(valve: pd.DataFrame, poke: pd.DataFrame, raw: pd.DataFrame,
                  layout: FluidicsLayout, mapping: dict[int, str]) -> pd.DataFrame:
    """One row per registered poke (see the module docstring).

    Columns: ``harp_time_s`` (PokeState = 1), ``poke_duration_s`` (beam break
    around it, NaN if its release is not in the data), ``final_valve_open_s``
    (NaN when no odor was delivered), ``odor_valve`` (lowest odor valve open at
    the delivery, -1 if none), ``odor_name``.
    """
    empty = pd.DataFrame(columns=["harp_time_s", "poke_duration_s", "final_valve_open_s",
                                  "odor_valve", "odor_name"])
    empty.attrs["dropped_t"] = np.zeros(0)
    pt = poke.loc[poke["value"] == 1, "t"].to_numpy("float64")
    if not len(pt):
        return empty
    # Beam break around each poke: last break at or before it, first release at or after it.
    # As in delphi-data's parse_data, a poke counts only inside a beam break
    # (onset <= poke <= release): a PokeState = 1 with no break before it, or after
    # that break's release (e.g. a register state the controller logs at start-up), is dropped.
    rt, rv = raw["t"].to_numpy("float64"), raw["value"].to_numpy()
    on, off = rt[rv == 1], rt[rv == 0]
    onset = _take(on, np.searchsorted(on, pt, side="right") - 1)
    prev_release = _take(off, np.searchsorted(off, pt, side="left") - 1)
    inside = np.isfinite(onset) & ~(prev_release > onset)
    dropped = pt[~inside]
    pt, onset = pt[inside], onset[inside]
    if not len(pt):
        empty.attrs["dropped_t"] = dropped
        return empty
    release = _take(off, np.searchsorted(off, pt, side="left"))
    duration = release - onset

    # Final valve openings with an odor valve open (the post-poke line flush opens the
    # final valve with no odor valve: not a delivery)
    vt, vv = valve["t"].to_numpy("float64"), valve["value"].to_numpy("int64")
    final = (vv >> layout.final_valve) & 1
    edge = np.diff(np.r_[0, final])
    rise_i, fall_t = np.flatnonzero(edge == 1), vt[edge == -1]
    odor_bits = odor_valves_of(vv[rise_i], layout)
    rise_t, odor_bits = vt[rise_i][odor_bits > 0], odor_bits[odor_bits > 0]
    open_s = _take(fall_t, np.searchsorted(fall_t, rise_t, side="right")) - rise_t

    # Each poke's delivery: the first such opening at or after it (1 ms slack), before the next poke
    m = np.searchsorted(rise_t, pt - 1e-3, side="left")
    has = _take(rise_t, m) < np.r_[pt[1:], np.inf]  # NaN (no opening left) compares False
    bits = np.where(has, _take(odor_bits, m, fill=0), 0).astype("int64")
    valves = [_valves(int(b), layout) for b in bits]
    out = pd.DataFrame({
        "harp_time_s": pt,
        "poke_duration_s": duration,
        "final_valve_open_s": np.where(has, _take(open_s, m), np.nan),
        "odor_valve": np.array([v[0] if v else NO_ODOR for v in valves], dtype="int64"),
        "odor_name": [odor_name(v, mapping) for v in valves],
    })
    out.attrs["dropped_t"] = dropped  # times of PokeState = 1 outside any beam break
    return out


def delivered_odor_changes(pokes_df: pd.DataFrame, initial_valve: int = NO_ODOR) -> pd.DataFrame:
    """Pokes that delivered a different odor than the last poke that delivered one
    (the first delivery of each new odor). Pokes without a delivery are skipped.
    *initial_valve*: the odor delivered last before these pokes (``NO_ODOR``: none)."""
    d = pokes_df[pokes_df["odor_valve"] >= 0].sort_values("harp_time_s", kind="stable")
    valves = d["odor_valve"].to_numpy("int64")
    change = valves != np.r_[initial_valve, valves[:-1]] if len(d) else np.zeros(0, bool)
    return d.loc[change, ["harp_time_s", "odor_valve", "odor_name"]].reset_index(drop=True)


# ── Controller outages ───────────────────────────────────────────────────────
def recording_runs(heartbeat_t, gap_s: float) -> np.ndarray:
    """[[start, end)] where the controller logged: runs of heartbeats no more than
    *gap_s* apart, each ending one heartbeat period after its last beat."""
    t = np.sort(np.asarray(heartbeat_t, dtype="float64"))
    if not len(t):
        return np.zeros((0, 2))
    cut = np.flatnonzero(np.diff(t) > gap_s)
    starts = t[np.r_[0, cut + 1]]
    ends = t[np.r_[cut, len(t) - 1]] + HEARTBEAT_PERIOD_S
    return np.column_stack([starts, ends])


def merge_runs(runs, gap_s: float) -> np.ndarray:
    """Recording runs merged where they overlap or are no more than *gap_s* apart."""
    runs = sorted((float(a), float(b)) for a, b in np.asarray(runs, dtype="float64").reshape(-1, 2))
    merged: list[list[float]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return np.asarray(merged, dtype="float64").reshape(-1, 2)


def outages(runs, start: float, end: float, gap_s: float) -> np.ndarray:
    """[[start, end)] within [start, end) not covered by the recording runs, longer than *gap_s*."""
    out, at = [], start
    for a, b in merge_runs(runs, gap_s):
        if b <= start or a >= end:
            continue
        if a - at > gap_s:
            out.append([at, min(a, end)])
        at = max(at, b)
    if end - at > gap_s:
        out.append([at, end])
    return np.asarray(out, dtype="float64").reshape(-1, 2)


def in_intervals(t, intervals) -> np.ndarray:
    """Whether each time lies in one of the sorted, disjoint [start, end) intervals."""
    t = np.asarray(t, dtype="float64")
    iv = np.asarray(intervals, dtype="float64").reshape(-1, 2)
    if not len(iv):
        return np.zeros(len(t), bool)
    i = np.searchsorted(iv[:, 0], t, side="right") - 1
    return (i >= 0) & (t < iv[np.clip(i, 0, None), 1])


# ── Poke rate ────────────────────────────────────────────────────────────────
def exponential_rate(event_t, grid, tau_s: float) -> np.ndarray:
    """Causal exponential-kernel rate (events/s) at each grid time, exactly.

    rate(t) = sum over events t_i <= t of exp(-(t - t_i) / tau) / tau: each event
    adds 1/tau and the rate decays with time constant tau. *grid* must be
    increasing and evenly spaced; events before the grid start count too.
    """
    from scipy.signal import lfilter

    grid = np.asarray(grid, dtype="float64")
    t = np.sort(np.asarray(event_t, dtype="float64"))
    out = np.zeros(len(grid))
    if not len(grid) or not len(t):
        return out
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    before = t[t < grid[0]]
    carry = np.sum(np.exp(-(grid[0] - before) / tau_s))  # state at grid[0] from earlier events
    t = t[(t >= grid[0]) & (t <= grid[-1])]
    k = np.searchsorted(grid, t, side="left")  # first grid point at or after each event
    impulse = np.zeros(len(grid))
    np.add.at(impulse, k, np.exp(-(grid[k] - t) / tau_s))
    impulse[0] += carry
    decay = np.exp(-step / tau_s)
    return lfilter([1.0], [1.0, -decay], impulse) / tau_s


def odor_at(times, changes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The odor (valve, name) in effect at each time: the last odor-change row at or
    before it (first deliveries: the odor delivered last)."""
    times = np.asarray(times, dtype="float64")
    i = np.searchsorted(changes["harp_time_s"].to_numpy("float64"), times, side="right") - 1
    valves = np.r_[NO_ODOR, changes["odor_valve"].to_numpy("int64")][i + 1]
    names = np.r_[["none"], changes["odor_name"].to_numpy(dtype=object)][i + 1]
    return valves, names


# ── Plots ────────────────────────────────────────────────────────────────────
#: Categorical slots (fixed order, validated for color-vision deficiency on adjacent
#: pairs); odors take them in valve order, "none" is grey
ODOR_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
NONE_COLOR = "#8a8a85"
TZ = "America/Los_Angeles"
DARK_START_H, DARK_END_H = 20.0, 6.0  # nominal lights off 20:00-06:00 Pacific
DAY_START_H = 13.0  # 24 h rows from 13:00 to 13:00: the dark period (center 01:00) in the middle


def odor_colors(names_by_valve: dict[int, str]) -> dict[str, str]:
    """Odor name -> color, in valve order (fixed slots, an odor keeps its color)."""
    colors = {"none": NONE_COLOR}
    for i, valve in enumerate(sorted(v for v in names_by_valve if v != NO_ODOR)):
        colors.setdefault(names_by_valve[valve], ODOR_COLORS[i % len(ODOR_COLORS)])
    return colors


def _legend(ax, colors: dict[str, str], used, **kw):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=colors[n], lw=2.5, label=n) for n in colors if n in used]
    if handles:
        ax.legend(handles=handles, title="Odor", frameon=False, fontsize=8, title_fontsize=8, **kw)


OUTAGE_COLOR = "salmon"
GAP_EDGE = "0.45"  # hatch color of the ephys gaps in the 24 h plot


def plot_overview(pokes: pd.DataFrame, rate: pd.DataFrame, changes: pd.DataFrame, epoch, path,
                  light: pd.DataFrame | None, colors: dict[str, str], tau_s: float, title: str,
                  outage_sort_s=(), outages_known: bool = True) -> None:
    """Light state, poke rate and poke raster over the whole epoch (sort time, s).

    Grey: the ephys gaps and filler. Salmon: the controller was not logging (no
    heartbeat; the rate is blank there). Odor changes: a downward triangle above
    the rate and a thin vertical line, in the new odor's color.
    """
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    from pirouette_data.chronic_behavior import _format_seconds_axis, _shade

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(16, 4.6),
                             gridspec_kw={"height_ratios": [0.45, 1.0, 0.32], "hspace": 0.12},
                             constrained_layout=True)
    ax_light, ax_rate, ax_raster = axes
    gaps = epoch.invalid_sort_time()
    for ax in axes:
        first = ax is ax_light
        _shade(ax, gaps, "0.8", alpha=0.6, label="Ephys gap / filler" if first else None)
        _shade(ax, outage_sort_s, OUTAGE_COLOR, alpha=0.45,
               label=f"{DEVICE} not logging" if first else None)
        for _, row in changes.iterrows():
            ax.axvline(row["sort_time_s"], color=colors.get(row["odor_name"], NONE_COLOR), lw=0.8,
                       alpha=0.7, zorder=3)
        ax.spines[["top", "right"]].set_visible(False)
    # Odor changes: downward triangles just above the rate panel
    above = blended_transform_factory(ax_rate.transData, ax_rate.transAxes)
    for _, row in changes.iterrows():
        ax_rate.plot(row["sort_time_s"], 1.04, marker="v", ms=8, color=colors.get(row["odor_name"], NONE_COLOR),
                     markeredgecolor="white", markeredgewidth=0.6, transform=above, clip_on=False, zorder=5)

    if light is not None and len(light) and np.isfinite(light["light_state"]).any():
        t = light["sort_time_s"].to_numpy()
        ax_light.plot(t, light["light_state"].to_numpy(), color="#1a1a19", lw=0.6)
        ax_light.set_ylim(-0.05, 1.05)
        ax_light.set_yticks([0, 1], ["off", "on"])
    else:
        ax_light.text(0.5, 0.5, "No light state (luminance not computed or not fitted)", ha="center",
                      va="center", transform=ax_light.transAxes, color="0.4", fontsize=8)
        ax_light.set_yticks([])
    ax_light.set_ylabel("Light", fontsize=9)
    ax_light.set_title(title if outages_known else f"{title}\n(no {DEVICE} heartbeat: outages unknown)",
                       fontsize=10, pad=4)

    ax_rate.plot(rate["sort_time_s"].to_numpy(), rate["poke_rate_per_min"].to_numpy(), color="#1a1a19", lw=0.6)
    ax_rate.set_ylabel(f"Pokes/min\n(tau {tau_s / 60:g} min)", fontsize=9)
    ax_rate.set_ylim(bottom=0)

    for name, group in pokes.groupby("odor_name", sort=False):
        ax_raster.vlines(group["sort_time_s"].to_numpy(), 0, 1, color=colors.get(name, NONE_COLOR), lw=0.5)
    ax_raster.set_yticks([])
    ax_raster.set_ylim(0, 1)
    ax_raster.set_ylabel("Pokes", fontsize=9)
    used = set(changes["odor_name"]) | set(pokes["odor_name"])
    _legend(ax_rate, colors, used, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if len(gaps) or len(outage_sort_s):
        ax_light.legend(loc="upper left", bbox_to_anchor=(1.0, 1.15), frameon=False, fontsize=8)
    ax_raster.set_xlim(0, epoch.duration_s)
    _format_seconds_axis(ax_raster)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def day_rows(harp_s, first_day_start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """(row index, hours since the row's 13:00 Pacific start) of Harp times."""
    from pirouette_data.ingestion import harp_to_datetime

    when = pd.DatetimeIndex(harp_to_datetime(pd.Series(np.asarray(harp_s, dtype="float64")), tz=TZ))
    shifted = when - pd.Timedelta(hours=DAY_START_H)
    day = (shifted.normalize().tz_localize(None) - first_day_start.tz_localize(None).normalize()).days
    starts = (shifted.normalize() + pd.Timedelta(hours=DAY_START_H))
    hours = (when - starts).total_seconds() / 3600.0
    return np.asarray(day), np.asarray(hours)


def plot_24h(pokes: pd.DataFrame, rate: pd.DataFrame, epoch, path, colors: dict[str, str],
             tau_s: float, title: str, changes: pd.DataFrame | None = None) -> None:
    """One row per 24 h, 13:00 to 13:00 Pacific (dark period 20:00-06:00 centered),
    day 1 on top: the poke rate above that day's poke raster, ticks colored by odor.
    Hatched grey: the ephys gaps and filler (from the rate grid's ``in_ephys``).
    Salmon: controller outages (rate NaN). Odor changes: a downward triangle at
    the top of the row, in the new odor's color (as in the overview)."""
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    from pirouette_data.ingestion import harp_to_datetime

    start_harp = epoch.harp_bounds[0]
    first = pd.DatetimeIndex(harp_to_datetime(pd.Series([start_harp]), tz=TZ))[0]
    first_day_start = (first - pd.Timedelta(hours=DAY_START_H)).normalize() + pd.Timedelta(hours=DAY_START_H)
    r_day, r_hour = day_rows(rate["harp_time_s"], first_day_start)
    p_day, p_hour = day_rows(pokes["harp_time_s"], first_day_start)
    n_days = int(max(r_day.max() if len(r_day) else 0, p_day.max() if len(p_day) else 0)) + 1

    values = rate["poke_rate_per_min"].to_numpy()
    # Common scale: the 99th percentile of the rate while poking (rarer peaks are clipped)
    active = values[np.isfinite(values) & (values > 1e-3)]
    top = float(np.percentile(active, 99)) if len(active) else 1.0
    row_h, rate_h, raster_h = 1.0, 0.62, 0.22  # rate in [0.28, 0.9] of the row, raster [0.02, 0.24]
    fig, ax = plt.subplots(figsize=(14, max(4.0, 0.55 * n_days + 1.5)), constrained_layout=True)
    ax.axvspan(DARK_START_H - DAY_START_H, DARK_END_H + 24 - DAY_START_H, color="0.88", zorder=0,
               label="Dark (20:00-06:00)")
    step = float(np.median(np.diff(rate["harp_time_s"]))) if len(rate) > 1 else 0
    no_ephys = ~rate["in_ephys"].to_numpy(bool) if "in_ephys" in rate else np.zeros(len(rate), bool)

    def spans(mask, x):
        """(start h, width h) of each run of True grid points, a point covering one step."""
        edges = np.diff(np.r_[0, mask.astype(int), 0])
        return [(x[a], x[b - 1] - x[a] + step / 3600.0)
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]

    for d in range(n_days):
        base = -d * row_h
        sel = r_day == d
        if sel.any():
            x, y = r_hour[sel], np.clip(values[sel] / top, 0, 1)
            # Ephys gaps and filler (grid points outside the recording): hatched grey,
            # so they read apart from the solid dark-period band
            if no_ephys[sel].any():
                ax.broken_barh(spans(no_ephys[sel], x), (base, 0.95), facecolor="none", edgecolor=GAP_EDGE,
                               hatch="////", lw=0, zorder=1)
            # Controller outages (rate NaN): salmon behind the row
            blank = ~np.isfinite(values[sel])
            if blank.any():
                ax.broken_barh(spans(blank, x), (base, 0.95), facecolor=OUTAGE_COLOR, alpha=0.45, lw=0, zorder=1)
            brk = np.flatnonzero(np.diff(x) > 3 * step / 3600.0) + 1  # grid holes (DST, epoch ends)
            ax.plot(np.insert(x, brk, np.nan), base + 0.28 + rate_h * np.insert(y, brk, np.nan),
                    color="#1a1a19", lw=0.6)
        sel = p_day == d
        for name in pd.unique(pokes.loc[sel, "odor_name"]):
            s = sel & (pokes["odor_name"].to_numpy() == name)
            ax.vlines(p_hour[s], base + 0.02, base + 0.02 + raster_h, color=colors.get(name, NONE_COLOR), lw=0.7)
        ax.axhline(base - 0.02, color="0.75", lw=0.4)
    # Odor changes: downward triangles above the rate band of their row
    if changes is not None and len(changes):
        c_day, c_hour = day_rows(changes["harp_time_s"], first_day_start)
        for d, h, name in zip(c_day, c_hour, changes["odor_name"]):
            ax.plot(h, -d * row_h + 0.95, marker="v", ms=7, color=colors.get(name, NONE_COLOR),
                    markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=5)
    labels =[(first_day_start + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in range(n_days)]
    ax.set_yticks([-d * row_h + 0.5 for d in range(n_days)], [f"Day {d + 1}  {lab}" for d, lab in enumerate(labels)],
                  fontsize=7)
    ax.set_ylim(-(n_days - 1) * row_h - 0.05, 1.0)
    ticks = np.arange(0, 25, 2)
    ax.set_xticks(ticks, [f"{int((DAY_START_H + h) % 24):02d}:00" for h in ticks])
    ax.set_xlim(0, 24)
    ax.set_xlabel("Time of day (Pacific)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    # Scale bar beside day 1: the height of the rate band
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot([1.01, 1.01], [0.28, 0.28 + rate_h], transform=trans, color="0.3", lw=1.2, clip_on=False)
    ax.text(1.017, 0.28 + rate_h / 2, f"{top:.2g}\npokes/min", transform=trans, fontsize=7, va="center",
            color="0.3")
    ax.set_title(f"{title}\nPer day: poke rate (exp. decay tau {tau_s / 60:g} min, common scale 0-{top:.2g} "
                 "pokes/min, clipped above) over the pokes, colored by odor")
    used = set(pokes["odor_name"])
    _legend(ax, colors, used, loc="upper left", bbox_to_anchor=(1.01, 0.97))
    from matplotlib.patches import Patch

    from matplotlib.lines import Line2D

    shading = [Patch(facecolor="0.88", label="Dark (20:00-06:00)")]
    if changes is not None and len(changes):
        shading.append(Line2D([], [], ls="", marker="v", ms=7, color="0.4", label="Odor change (new odor's color)"))
    if no_ephys.any():
        shading.append(Patch(facecolor="none", edgecolor=GAP_EDGE, hatch="////", lw=0, label="Ephys gap / filler"))
    if not np.isfinite(values).all():
        shading.append(Patch(facecolor=OUTAGE_COLOR, alpha=0.45, label=f"{DEVICE} not logging"))
    if ax.get_legend() is not None:
        ax.add_artist(ax.get_legend())
    ax.legend(handles=shading, loc="upper left", bbox_to_anchor=(1.01, 0.6), frameon=False, fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)
