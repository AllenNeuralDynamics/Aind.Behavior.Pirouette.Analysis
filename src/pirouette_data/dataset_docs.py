"""README.md and metadata.json for the folders the chronic behavior collector writes.

Every modality folder ``<session>/<modality>/`` gets

* ``README.md``: what each file, column and plot is, how the values were computed,
  the time base and how to load the files, with this session's numbers filled in;
* ``metadata.json``: the same in machine-readable form, plus the provenance
  (software versions, Code Ocean run, parameters, the epoch, each segment's
  inputs) and checks on the tables.

``<session>/README.md`` lists the modalities. Column descriptions come from the
tables' own schema metadata (``pirouette:columns``), so they always match the
files. A modality without an entry in :data:`DESCRIBERS` gets the generic text,
so a new modality is documented without changing this module (better with an
entry).
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import socket
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TOOL = "pirouette_data chronic behavior collector"
PACKAGE = "aind-behavior-pirouette-analysis"
REPOSITORY = "https://github.com/AllenNeuralDynamics/Aind.Behavior.Pirouette.Analysis"
README = "README.md"
METADATA = "metadata.json"
TZ = "America/Los_Angeles"
#: Software whose versions go in metadata.json (when installed)
SOFTWARE = ("numpy", "pandas", "pyarrow", "scipy", "matplotlib", "swc-aeon", "opencv-python", "boto3", "s3fs")
#: Code Ocean run context, from the environment (when set)
CODEOCEAN_ENV = ("CO_COMPUTATION_ID", "CO_CAPSULE_ID", "CO_PIPELINE_ID", "CO_CPUS", "CO_MEMORY")


# ── Provenance ───────────────────────────────────────────────────────────────
def _git_head(path: Path) -> tuple[str | None, bool | None]:
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "-uno"], capture_output=True,
                               text=True, timeout=10, check=True).stdout.strip()
        return head or None, bool(dirty)
    except Exception:
        return None, None


def package_version() -> dict:
    """This package's version and git commit (from pip's direct_url.json for a
    git install, the checkout's HEAD for an editable one)."""
    out = {"name": PACKAGE, "repository": REPOSITORY, "version": None, "commit": None}
    try:
        dist = importlib.metadata.distribution(PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        return out
    out["version"] = dist.version
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except Exception:
        direct = {}
    vcs = direct.get("vcs_info") or {}
    if vcs.get("commit_id"):
        out["commit"] = vcs["commit_id"]
        if vcs.get("requested_revision"):
            out["requested_revision"] = vcs["requested_revision"]
        out["installed_from"] = direct.get("url")
    elif (direct.get("dir_info") or {}).get("editable"):
        out["commit"], out["local_changes"] = _git_head(Path(__file__).resolve().parent)
        out["installed_from"] = "editable install"
    return out


def tool_version(pkg: dict | None = None) -> str:
    pkg = pkg or package_version()
    commit = pkg.get("commit")
    if not commit:
        return str(pkg.get("version"))
    return f"{pkg.get('version')} ({commit[:7]}{', with local changes' if pkg.get('local_changes') else ''})"


def software_versions() -> dict:
    pkg = package_version()
    out = {"pirouette_data": pkg, "python": platform.python_version()}
    for name in SOFTWARE:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def codeocean_context() -> dict:
    """The Code Ocean run this is part of, from its environment variables."""
    found = {k.lower().removeprefix("co_"): os.environ[k] for k in CODEOCEAN_ENV if os.environ.get(k)}
    return {"in_code_ocean": bool(found), **found}


def export_block(runtime_s: float | None = None) -> dict:
    pkg = package_version()
    out = {"tool": TOOL, "tool_version": tool_version(pkg),
           "created": datetime.now().astimezone().isoformat(timespec="seconds"), "host": socket.gethostname()}
    if runtime_s is not None:
        out["runtime_s"] = round(float(runtime_s), 1)
    return out


# ── Reading the folder ───────────────────────────────────────────────────────
def _harp_times(harp_s) -> tuple[list[str], list[str]]:
    from pirouette_data.ingestion import harp_to_datetime

    s = pd.Series(np.asarray(harp_s, dtype="float64"))
    utc = harp_to_datetime(s, tz="UTC")
    local = utc.dt.tz_convert(TZ)
    return ([t.isoformat() for t in utc], [t.isoformat() for t in local])


def _time_point(harp_s: float, sort_s: float | None) -> dict:
    utc, local = _harp_times([harp_s])
    out = {"harp_time_s": float(harp_s), "utc": utc[0], "pacific": local[0]}
    if sort_s is not None:
        out["sort_time_s"] = float(sort_s)
    return out


def _percentile_from_hist(hist, edges, q):
    total = hist.sum()
    if not total:
        return None
    i = int(np.searchsorted(np.cumsum(hist), q / 100 * total))
    i = min(i, len(hist) - 1)
    return float(10 ** ((edges[i] + edges[i + 1]) / 2))


#: Tables up to this many rows get exact interval percentiles; larger ones binned
EXACT_ROWS = 20_000_000


def table_stats(parquet_path: Path, epoch) -> tuple[dict, dict]:
    """(summary, checks) of a table, from one pass in blocks over its time columns.

    The intervals between rows: exact percentiles up to :data:`EXACT_ROWS` rows;
    above, binned on a log scale (0.01 decade, about 2%), so memory stays small.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    rows = pf.metadata.num_rows
    names = pf.schema_arrow.names
    if "harp_time_s" not in names or not rows:
        return {"rows": rows}, {}
    cols = [c for c in ("harp_time_s", "sort_time_s", "in_ephys") if c in names]
    lo, hi, nb = -6.0, 7.0, 1300
    edges = np.linspace(lo, hi, nb + 1)
    hist = np.zeros(nb, dtype="int64")
    prev = first = first_sort = last_sort = None
    decreasing = repeated = outside = in_ephys = 0
    max_dt = 0.0
    exact = [] if rows <= EXACT_ROWS else None
    for batch in pf.iter_batches(5_000_000, columns=cols):
        h = batch.column("harp_time_s").to_numpy(zero_copy_only=False).astype("float64")
        if not len(h):
            continue
        if first is None:
            first = float(h[0])
        dt = np.diff(np.r_[prev, h]) if prev is not None else np.diff(h)
        prev = float(h[-1])
        decreasing += int((dt < 0).sum())
        repeated += int((dt == 0).sum())
        pos = dt[dt > 0]
        if len(pos):
            hist += np.histogram(np.clip(np.log10(pos), lo, hi - 1e-9), bins=nb, range=(lo, hi))[0]
            max_dt = max(max_dt, float(pos.max()))
            if exact is not None:
                exact.append(pos)
        if "sort_time_s" in batch.schema.names:
            s = batch.column("sort_time_s").to_numpy(zero_copy_only=False)
            first_sort = float(s[0]) if first_sort is None else first_sort
            last_sort = float(s[-1])
            outside += int(((s < 0) | (s >= epoch.duration_s)).sum())
        if "in_ephys" in batch.schema.names:
            in_ephys += int(batch.column("in_ephys").to_numpy(zero_copy_only=False).sum())
    summary = {
        "rows": rows,
        "first_row": _time_point(first, first_sort),
        "last_row": _time_point(prev, last_sort),
        "span_s": float(prev - first),
    }
    if rows > 1 and hist.sum():
        if exact is not None:
            dts = np.concatenate(exact)
            q = dict(zip(("p5", "median", "p95", "p99"), np.percentile(dts, [5, 50, 95, 99]).tolist()))
            over = int((dts > 10 * q["median"]).sum())
            how = "exact"
        else:
            q = {k: _percentile_from_hist(hist, edges, v) for k, v in
                 (("p5", 5), ("median", 50), ("p95", 95), ("p99", 99))}
            over = int(hist[edges[:-1] >= np.log10(10 * q["median"])].sum())
            how = "binned at 0.01 decade (about 2%)"
        summary["row_interval_s"] = {**q, "max": max_dt, "over_10x_median": over,
                                     "note": f"between consecutive rows (repeated times excluded); percentiles {how}"}
    if "in_ephys" in cols:
        summary["rows_in_ephys"] = in_ephys
        summary["fraction_in_ephys"] = in_ephys / rows
    checks = {"harp_time_s_in_order": decreasing == 0, "rows_out_of_order": decreasing,
              "rows_with_repeated_harp_time": repeated}
    if "sort_time_s" in cols:
        checks["rows_outside_epoch"] = outside
    return summary, checks


def file_inventory(folder: Path) -> dict[str, dict]:
    """Every file in the folder (except the docs): size, and shape or rows."""
    from pirouette_data.chronic_behavior import read_metadata

    out = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.name in (README, METADATA):
            continue
        entry = {"size_bytes": p.stat().st_size}
        try:
            if p.suffix == ".parquet":
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(p)
                entry["rows"] = pf.metadata.num_rows
                meta = read_metadata(p).get("pirouette:columns", {})
                entry["columns"] = {n: meta.get(n, {"dtype": str(pf.schema_arrow.field(n).type)})
                                    for n in pf.schema_arrow.names}
            elif p.suffix == ".npy":
                arr = np.load(p, mmap_mode="r")
                entry["shape"] = list(arr.shape)
                entry["dtype"] = [[n, str(arr.dtype[n])] for n in arr.dtype.names] if arr.dtype.names else str(arr.dtype)
                del arr
            elif p.suffix == ".csv":
                entry["rows"] = max(sum(1 for _ in p.open(encoding="utf-8")) - 1, 0)
        except Exception as exc:  # an unreadable file is listed, not fatal
            entry["error"] = str(exc)
        out[p.name] = entry
    return out


def segment_inputs(parts, empty) -> list[dict]:
    """Each segment: rows, source files and the scalar settings of its part."""
    import pyarrow.parquet as pq

    from pirouette_data.chronic_behavior import read_metadata, segment_index_of

    out = []
    for p in parts:
        info = read_metadata(p).get("pirouette:info", {})
        names = sorted(Path(str(f)).name for f in info.get("files", []))
        entry = {"segment": segment_index_of(p.name), "part": p.name, "rows": pq.ParquetFile(p).metadata.num_rows,
                 "source_files": {"count": len(names), "first": names[0] if names else None,
                                  "last": names[-1] if names else None}}
        entry.update({k: v for k, v in info.items() if k != "files"})
        out.append(entry)
    out += [{"segment": segment_index_of(p.name), "part": p.name, "rows": 0} for p in empty]
    return sorted(out, key=lambda e: e["segment"])


# ── What each modality's folder holds ────────────────────────────────────────
@dataclass
class Context:
    """What a describer sees: the modality folder and the collector's results."""

    session: str
    modality: str
    folder: Path
    epoch: object
    params: dict
    info: dict  # pirouette:info of the main table
    plot_info: dict
    stats: dict  # table_stats summary of the main table
    segments: list = field(default_factory=list)

    @property
    def stem(self) -> str:
        return f"{self.session}_{self.modality}"

    def path(self, suffix: str) -> Path:
        return self.folder / f"{self.stem}{suffix}"


@dataclass
class Doc:
    """A modality's description (markdown) and its machine-readable twin."""

    summary: str  # first paragraph of the README
    time_source: str  # what harp_time_s is for this stream
    files: dict  # file suffix after <session>_<modality> -> contents
    sections: list  # [(heading, markdown)]
    computation: dict
    parameters: dict  # effective values
    summary_stats: dict = field(default_factory=dict)
    loading: str = ""


def _md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _fmt_s(seconds) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "n/a"
    s = float(seconds)
    if s == 0:
        return "0 s"
    if s < 1:
        return f"{s * 1e3:.3g} ms"
    if s < 120:
        return f"{s:.4g} s"
    if s < 7200:
        return f"{s / 60:.3g} min"
    return f"{s / 3600:,.1f} h"


def _interval_sentence(stats: dict) -> str:
    iv = stats.get("row_interval_s")
    if not iv:
        return ""
    return (f"Measured spacing between rows: median {_fmt_s(iv['median'])}, 5-95% {_fmt_s(iv['p5'])} to "
            f"{_fmt_s(iv['p95'])}, 99% under {_fmt_s(iv['p99'])}, longest {_fmt_s(iv['max'])} "
            f"({iv['over_10x_median']:,} gaps over 10x the median).")


def _plot_gaps_sentence(ctx: Context, what: str) -> str:
    g = ctx.plot_info or {}
    if "gaps" not in g:
        return ""
    return (f"In this session the plot shades {g['gaps']:,} span(s) with no {what} samples, "
            f"{_fmt_s(g.get('gap_total_s', 0))} in all (including before the first and after the last sample).")


def _loading_generic(ctx: Context, tables: list[str]) -> str:
    first = f"{ctx.stem}{tables[0]}"
    lines = ["import json", "import numpy as np, pandas as pd, pyarrow.parquet as pq", "",
             f'df = pd.read_parquet("{first}.parquet")']
    for t in tables[1:]:
        var = t.strip("_") or "table"
        lines.append(f'{var} = pd.read_parquet("{ctx.stem}{t}.parquet")')
    lines += ["", "# Column descriptions and the epoch",
              f'meta = pq.read_schema("{first}.parquet").metadata',
              'columns = json.loads(meta[b"pirouette:columns"])',
              'epoch = json.loads(meta[b"pirouette:epoch"])', "",
              "# With Phy spike times (sort_time_s is on the spikes' time base)",
              "spike_s = spike_times / sample_rate",
              'keep = df["in_ephys"]  # rows while ephys was recording']
    return "\n".join(lines)


def describe_generic(ctx: Context) -> Doc:
    return Doc(
        summary=(f"The `{ctx.modality}` behavior stream over the sort's epoch, one row per sample. This modality "
                 "has no dedicated description: the columns below come from the table's own metadata."),
        time_source="the stream's own hardware Harp timestamps (see the column description)",
        files={".parquet": "every sample, in time order",
               ".npy": "the same rows as a NumPy structured array",
               ".png": "overview plot: one panel per numeric column, each pixel column the min-max band of "
                       "its samples; salmon: no samples for more than `gap_s`; grey: ephys gaps and filler"},
        sections=[("Plot", f"`{ctx.stem}.png`: one panel per numeric column against sort time. The axis is cut "
                   "into 4,000 pixel columns and each shows the band from the lowest to the highest sample in "
                   "it, so every sample is drawn. " + _plot_gaps_sentence(ctx, ctx.modality))],
        computation={"finalize": "none", "plot": "min-max band per pixel column (4,000 columns)"},
        parameters={"gap_s": float(ctx.params.get("gap_s", 1.0))},
        loading=_loading_generic(ctx, [""]),
    )


def _timing_totals(segments: list[dict]) -> dict:
    timed = [s.get("timing", {}) for s in segments if isinstance(s.get("timing"), dict)]
    if not timed:
        return {}
    out = {"source": timed[0].get("source"), "description": timed[0].get("description")}
    if timed[0].get("source") == "onix_clock":
        out["samples"] = int(sum(t.get("samples", 0) for t in timed))
        out["samples_timed_by_clock"] = int(sum(t.get("samples_timed_by_clock", 0) for t in timed))
        out["files_without_harp_sync"] = sorted({Path(f).name for t in timed for f in t.get("files_without_harp_sync", [])})
        meds = [t["seconds_minus_clock_time_ms"]["median"] for t in timed if "seconds_minus_clock_time_ms" in t]
        if meds:
            out["seconds_minus_clock_time_ms_segment_medians"] = {"min": float(min(meds)), "max": float(max(meds))}
    return out


def _sample_column(parquet_path: Path, column: str, max_groups: int = 40) -> np.ndarray:
    """A column from up to *max_groups* row groups spread over the table (cheap on any size)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    n = pf.num_row_groups
    if not n:
        return np.zeros(0)
    picks = np.unique(np.linspace(0, n - 1, min(n, max_groups)).astype(int))
    return pf.read_row_groups(list(picks), columns=[column]).column(column).to_numpy(zero_copy_only=False)


def describe_acceleration(ctx: Context) -> Doc:
    from pirouette_data.chronic_behavior import (
        BNO_DEFAULT_TIME,
        acceleration_downsample_hz,
    )

    hz = acceleration_downsample_hz(ctx.params)
    time_source = ctx.params.get("time") or BNO_DEFAULT_TIME
    gap_s = float(ctx.params.get("gap_s", 1.0))
    timing = _timing_totals(ctx.segments)
    files = sum(s.get("source_files", {}).get("count", 0) for s in ctx.segments)
    mag = _sample_column(ctx.path(".parquet"), "acceleration_magnitude_m_s2")
    mag_median = float(np.median(mag)) if len(mag) else None
    sampling = ("Every sample the sensor logged: nothing is filtered, resampled or interpolated."
                if hz is None else
                f"Downsampled to {hz:g} Hz: the mean of each 1/{hz:g} s bin on the absolute Harp grid (bin k "
                f"covers [k/{hz:g}, (k+1)/{hz:g}) s, stamped at its center), a boxcar that also low-passes. "
                "Bins without samples get no row. The magnitude is the mean of the per-sample magnitudes, so "
                "movement does not cancel out.")
    if time_source == "onix_clock":
        timing_md = ("Each sample's `Value.Clock` (the ONIX hardware clock count at which it was read) is mapped "
                     "to Harp time through the same hour's Harp sync file (`behavior/OnixHarpSyncData/`, or the "
                     "copy in `ecephys/`): linearly between the sync rows (`Value.Clock` latched at each "
                     "`Value.HarpTime` second), and at the hour's measured rate before the first and after the "
                     "last row. The ephys samples get exactly this mapping, so acceleration and spikes share one "
                     "clock.")
        if timing.get("samples"):
            timing_md += (f" Here {timing['samples_timed_by_clock']:,} of {timing['samples']:,} samples were "
                          "timed this way")
            missing = timing.get("files_without_harp_sync") or []
            timing_md += (f"; {len(missing)} file(s) had no usable sync file and keep the PC's `Seconds`: "
                          f"{', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}." if missing else ".")
        rng = timing.get("seconds_minus_clock_time_ms_segment_medians")
        if rng:
            timing_md += (f" The files' `Seconds` column (the PC's stamp, not used) is late by a per-segment median "
                          f"of {rng['min']:+.1f} to {rng['max']:+.1f} ms.")
    else:
        timing_md = ("`harp_time_s` is the file's `Seconds` column: the Harp time the acquisition PC attached when "
                     "it handled each sample (parameter `time` = `seconds`). It is late by a delay that varies, "
                     "typically 10-20 ms and seconds in some hours, so it is not exactly on the spikes' clock.")
    sections = [
        ("Source", f"The head-mounted BNO055 IMU's hourly files, "
                   f"`behavior/OnixBNO055Data/OnixBNO055Data_<YYYY-MM-DDTHH-MM-SS>.csv` ({files:,} files in "
                   f"{len(ctx.segments)} segment(s)): `Value.Acceleration.X/Y/Z` and `Value.Clock`. Rows that do "
                   "not parse are dropped."),
        ("Timing", timing_md),
        ("Sampling", f"{sampling} About 100 Hz natively. {_interval_sentence(ctx.stats)} Samples are not evenly "
                     "spaced: the jitter is in the ONIX clock too (`Value.Clock`), so it is in when the sensor is "
                     "polled over the headstage link, not only in how samples are stamped; the average rate stays "
                     "at 100 Hz, so it does not add up. `harp_time_s` is strictly increasing. Use it, not the row "
                     "index, for time, and resample onto a regular grid before analyses that assume even spacing."),
        ("Values", "Acceleration in m/s² along the sensor's own axes, fixed to the headstage (not to the arena), "
                   "as the BNO055 reports it. `acceleration_magnitude_m_s2` = sqrt(x² + y² + z²) of each sample. "
                   + (f"Median magnitude in this session: {mag_median:.3g} m/s² (from {len(mag):,} samples spread "
                      "over the recording); near zero at rest, consistent with gravity removed. "
                      if mag_median is not None else "")
                   + "Where the BNO055 stopped logging there are no rows; nothing is filled in."),
        ("Plot", f"`{ctx.stem}.png`: a day/night strip (nominal lights on 06:00-20:00 Pacific), then magnitude, "
                 "X, Y and Z against sort time. The axis is cut into 4,000 pixel columns and each shows the band "
                 "from the lowest to the highest sample in it, so every sample is drawn. Salmon: no samples for "
                 f"more than {_fmt_s(gap_s if hz is None else max(gap_s, 1.5 / hz))}; grey: the ephys gaps and "
                 "filler. " + _plot_gaps_sentence(ctx, "acceleration")),
    ]
    loading = "\n".join([
        "import numpy as np, pandas as pd", "",
        "# Large: memory-map the .npy (read on access), or read only the columns you need",
        f'acc = np.load("{ctx.stem}.npy", mmap_mode="r")',
        't = acc["sort_time_s"]',
        "i0, i1 = np.searchsorted(t, [3600.0, 7200.0])",
        "hour_2 = acc[i0:i1]  # one hour of samples", "",
        f'mag = pd.read_parquet("{ctx.stem}.parquet", columns=["sort_time_s", "acceleration_magnitude_m_s2"])',
        'keep = acc["in_ephys"]  # behavior while ephys was recording',
    ])
    return Doc(
        summary=("Head-mounted BNO055 IMU acceleration over the sort's epoch, "
                 + ("every sample (about 100 Hz)." if hz is None else f"downsampled to {hz:g} Hz.")),
        time_source=("the sample's ONIX `Value.Clock` mapped through the Harp sync rows' `Value.HarpTime` "
                     "(hardware; the spikes get the same mapping)" if time_source == "onix_clock"
                     else "the file's `Seconds` (the PC's stamp)"),
        files={".parquet": "every sample" if hz is None else f"one row per 1/{hz:g} s bin",
               ".npy": "the same rows as a NumPy structured array (memory-mappable)",
               ".png": "overview plot: magnitude, X, Y, Z under a day/night strip"},
        sections=sections,
        computation={"source": "behavior/OnixBNO055Data/OnixBNO055Data_<hour>.csv",
                     "time": timing or {"source": time_source},
                     "sampling": "every sample" if hz is None else f"mean of 1/{hz:g} s bins on the Harp grid",
                     "magnitude": "sqrt(x^2 + y^2 + z^2) per sample",
                     "plot": "min-max band per pixel column (4,000 columns)"},
        parameters={"time": time_source, "downsample_hz": hz, "gap_s": gap_s},
        summary_stats={"source_files": files, "median_magnitude_m_s2": mag_median,
                       "median_magnitude_samples": int(len(mag))},
        loading=loading,
    )


def _clock(minutes) -> str:
    if minutes is None or not np.isfinite(minutes):
        return "n/a"
    m = int(round(float(minutes))) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def describe_luminance(ctx: Context) -> Doc:
    from pirouette_data import luminance as lum
    from pirouette_data.light_cycle import DEFAULT_KNOT_HOURS
    from pirouette_data.light_cycle_adaptive import EVENT_WINDOW_MIN, MIN_EVENT_COVERAGE

    info = ctx.info
    camera, sample_hz, mode = info.get("camera", "TopCamera"), info.get("sample_hz", 0.25), info.get("mode", "keyframe")
    scaling = info.get("scaling", lum.DEFAULT_SCALING)
    fitted = bool(info.get("light_cycle"))
    ramps = {}
    ev_path = ctx.path("_ramp_events.csv")
    if ev_path.exists():
        ev = pd.read_csv(ev_path)
        for edge, g in ev.groupby("edge"):
            ok = g[g["fitted"].astype(bool)]
            ramps[edge] = {"ramps": int(len(g)), "fitted": int(len(ok)),
                           "median_start": _clock(ok["start_min"].median()) if len(ok) else "n/a",
                           "median_duration_min": float(ok["duration_min"].median()) if len(ok) else None}
    scale_md = {"minmax": "the minimum over the epoch becomes 0 and the maximum 1 (no clipping)",
                "absolute": "the two-sample average as is (already 0-1)",
                "percentile": (f"the {ctx.params.get('low_percentile', lum.DEFAULT_LOW_PERCENTILE):g}th and "
                               f"{ctx.params.get('high_percentile', lum.DEFAULT_HIGH_PERCENTILE):g}th percentiles "
                               "become 0 and 1, clipped")}.get(scaling, scaling)
    model_md = (
        "The model is y(t) = b(t) + A(t)·s(t), fitted to `luminance_norm`. b(t) is the dark level and "
        f"b(t) + A(t) the light level, each piecewise-linear with a knot every {DEFAULT_KNOT_HOURS:g} h, so slow "
        "drifts in camera brightness are absorbed. s(t) is the light state: 0 off, 1 on, a linear ramp in between. "
        "Every lights-on and lights-off ramp gets its own start time, duration and step height, fitted from the "
        f"data within ±{EVENT_WINDOW_MIN:g} min of it. A ramp with less than {MIN_EVENT_COVERAGE:.0%} of the "
        "expected samples in that window keeps the nominal start and the shared duration, and is marked "
        "`fitted = False`. `light_on` = 1 where `light_state` ≥ 0.5.")
    if fitted and ramps:
        model_md += " In this session: " + "; ".join(
            f"lights-{edge}: {r['fitted']} of {r['ramps']} ramps fitted, median start {r['median_start']} Pacific, "
            f"median duration {r['median_duration_min']:.3g} min" if r["median_duration_min"] is not None else
            f"lights-{edge}: {r['fitted']} of {r['ramps']} ramps fitted" for edge, r in sorted(ramps.items())) + "."
    elif not fitted:
        model_md += (" **Not fitted in this session** (`light_state` is NaN): "
                     + ("; ".join(info.get("notes", [])) or "see `notes` in metadata.json") + ".")
    sections = [
        ("Source", f"The behavior camera's video (`{camera}`), as hourly chunks under "
                   f"`behavior-videos/{camera}/{camera}_<YYYY-MM-DDTHH-MM-SS>.mp4`. Each chunk's CSV gives every "
                   "frame's Harp time: the Output Expander's hardware timestamp of the trigger pulse that exposed "
                   "the frame. The room lighting sets the image brightness, so luminance tracks the light cycle."),
        ("Sampling", f"One frame about every {1 / float(sample_hz):g} s (`sample_hz` = {sample_hz:g}, `mode` = "
                     f"`{mode}`" + (": the keyframe of each group of pictures, which decodes on its own" if mode ==
                                    "keyframe" else "") + "). " + _interval_sentence(ctx.stats)
                     + " Rows are unique by (`video_file`, `video_frame`); duplicate frames are dropped."),
        ("Values", "Each sampled frame is shrunk to 16 × 16 pixels, each the average of its block of the full "
                   "frame, keeping brightness only (greyscale, 0-255). `luminance_raw` is the mean of those 256 "
                   "pixels / 255 (0-1): the average brightness of the whole frame. `luminance_2f` = "
                   "(l_t + l_{t-1}) / 2 (the first row uses the second sample). `luminance_norm` is "
                   f"`luminance_2f` scaled over the whole epoch (`scaling` = `{scaling}`): {scale_md}."),
        ("Light-cycle model", model_md),
        ("Plots", f"`{ctx.stem}.png`: normalized luminance (top) and the light state (bottom, if fitted) against "
                  "sort time, a line through every sample, broken and shaded salmon where samples are more than 10× "
                  "the median spacing apart; grey: the ephys gaps and filler. " + _plot_gaps_sentence(ctx, "luminance")
                  + " `_ramps_on.png` / `_ramps_off.png`: every ramp with its fit; `_ramp_summary.png`: the ramp "
                  "start times and durations across days."),
    ]
    loading = "\n".join([
        "import json, numpy as np, pandas as pd", "",
        f'lum = pd.read_parquet("{ctx.stem}.parquet")',
        f'ramps = pd.read_csv("{ctx.stem}_ramp_events.csv")',
        f'fit = json.load(open("{ctx.stem}_light_cycle.json"))', "",
        "# Light state at each spike (sort_time_s is on the spikes' time base)",
        "spike_s = spike_times / sample_rate",
        'light_at_spike = np.interp(spike_s, lum["sort_time_s"], lum["light_state"])',
    ])
    return Doc(
        summary=(f"Luminance of the behavior camera (`{camera}`) over the sort's epoch, one row per sampled "
                 "frame, and the light cycle fitted to it (lights on/off, with every dawn and dusk ramp)."),
        time_source="the Output Expander's hardware timestamp of the frame's trigger pulse (from the camera CSV)",
        files={".parquet": "one row per sampled video frame",
               ".npy": "the same rows as a NumPy structured array",
               ".png": "normalized luminance and light state against sort time",
               "_ramp_events.csv": "one row per lights-on / lights-off ramp: `date`, `edge` (on/off), `fitted`, "
                                   "`start_min` and `end_min` (minutes after local midnight), `start_clock`, "
                                   "`duration_min`, `jump` (step height), `nominal_start_min`, `rmse`, `n` "
                                   "(samples in the window)",
               "_light_cycle.json": "the base fit's parameters and its hourly baseline knots (`lo_knots`, `hi_knots`)",
               "_ramps_on.png": "every lights-on ramp with its fit",
               "_ramps_off.png": "every lights-off ramp with its fit",
               "_ramp_summary.png": "ramp start times and durations across days"},
        sections=sections,
        computation={"source": f"behavior-videos/{camera}/{camera}_<hour>.mp4 and .csv",
                     "frame_value": "16 x 16 greyscale thumbnail (block means), mean / 255",
                     "luminance_2f": "(l_t + l_{t-1}) / 2; first row uses the second sample",
                     "scaling": scaling,
                     "light_cycle_model": {"model": "y(t) = b(t) + A(t) * s(t)", "knot_hours": DEFAULT_KNOT_HOURS,
                                           "ramp_window_min": EVENT_WINDOW_MIN,
                                           "min_ramp_coverage": MIN_EVENT_COVERAGE, "light_on": "light_state >= 0.5",
                                           "fitted": fitted, "ramps": ramps}},
        parameters={"camera": camera, "sample_hz": sample_hz, "mode": mode, "scaling": scaling,
                    "light_cycle": bool(ctx.params.get("light_cycle", True))},
        summary_stats={"light_cycle_fitted": fitted, "ramps": ramps, "notes": info.get("notes", [])},
        loading=loading,
    )


def describe_poke(ctx: Context) -> Doc:
    from pirouette_data import pokes

    p = pokes.poke_params(ctx.params)
    layout = pokes.FLUIDICS[p["fluidics_version"]]
    info = ctx.info
    poke_df = pd.read_parquet(ctx.path(".parquet"))
    changes = pd.read_parquet(ctx.path("_odor_changes.parquet")) if ctx.path("_odor_changes.parquet").exists() else None
    outage = (pd.read_parquet(ctx.path("_controller_outages.parquet"))
              if ctx.path("_controller_outages.parquet").exists() else None)

    # Per odor: pokes, beam break and delivery durations
    per_odor = []
    for (valve, name), g in poke_df.groupby(["odor_valve", "odor_name"], sort=True):
        per_odor.append({"odor_valve": int(valve), "odor_name": name, "pokes": int(len(g)),
                         "median_poke_duration_s": float(g["poke_duration_s"].median()),
                         "median_final_valve_open_s": (float(g["final_valve_open_s"].median())
                                                       if g["final_valve_open_s"].notna().any() else None)})
    odor_rows = "\n".join(
        f"| {r['odor_valve'] if r['odor_valve'] >= 0 else '-1 (none)'} | {r['odor_name']} | {r['pokes']:,} | "
        f"{_fmt_s(r['median_poke_duration_s'])} | {_fmt_s(r['median_final_valve_open_s'])} |" for r in per_odor)
    mapping = p["odor_mapping"]
    mapping_md = (", ".join(f"valve {v} = {n}" for v, n in sorted(mapping.items())) if mapping
                  else "none given: odors are named `valve<N>`")
    change_list = []
    if changes is not None and len(changes):
        _, local = _harp_times(changes["harp_time_s"])
        for (_, r), when in zip(changes.iterrows(), local):
            change_list.append({"pacific": when[:19].replace("T", " "), "sort_time_s": float(r["sort_time_s"]),
                                "odor_valve": int(r["odor_valve"]), "odor_name": r["odor_name"]})
    change_rows = "\n".join(f"| {c['pacific']} | {c['sort_time_s']:,.1f} | {c['odor_valve']} | {c['odor_name']} |"
                            for c in change_list[:60])
    n_out = 0 if outage is None else len(outage)
    out_s = 0.0 if outage is None else float(outage["duration_s"].sum())
    longest = 0.0 if not n_out else float(outage["duration_s"].max())

    registers_md = "\n".join([
        "| Register | Address | Used for |", "|---|---|---|",
        "| `ValveState` | 32 | valve bitmask (U16): final valve and the charged odor valve |",
        "| `PokeState` | 61 | 1 = poke registered: the poke time |",
        "| `RawPokeState` | 62 | IR beam broken (1) / released (0): the poke duration |",
        "| heartbeat | 8 | Harp core timestamp-second event, 1 Hz while the controller logs: its gaps are outages |"])
    sections = [
        ("Source", "The Delphi controller's (Harp device 1409) register files, "
                   "`behavior/DelphiController/DelphiController_<address>_<YYYY-MM-DDTHH-MM-SS>.bin`, read with the "
                   "Aeon API's Harp reader (as `delphi_data.ingestion` does). Every time is the controller's own "
                   "hardware Harp timestamp of the event, on the same White Rabbit-distributed Harp clock as the "
                   "spikes. Each segment reads its own hours plus one on each side, so a poke at an hour boundary "
                   "gets its beam release and valve events.\n\n" + registers_md),
        ("Valves and odors", f"Fluidics **{layout.name}**: final valve = `ValveState` bit {layout.final_valve}, "
                             f"odor valves from bit {layout.odor_valve_start}"
                             + (" (bit 1 is the vacuum)" if layout.name == "v1" else " (bits 0-2 are the proportional "
                                                                                    "valves)")
                             + ". Valves are numbered by their `ValveState` bit (0-based), as in the odor mapping "
                             f"(`<valve>_<name>`): {mapping_md}. Experiment type: **{p['experiment_type']}**. "
                             "Which chemical is on which valve comes only from the odor mapping; the data record "
                             "valve numbers."),
        ("Pokes", "One row per `PokeState` = 1 event (the controller registers a poke once the beam has been broken "
                  "for its minimum poke time). As in delphi-data, a poke counts only inside a beam break (beam onset "
                  "≤ poke ≤ release); a `PokeState` = 1 outside one (e.g. a register state logged at start-up) is "
                  f"dropped ({info.get('pokes_dropped_no_beam_break', 0)} in this session).\n\n"
                  "* `poke_duration_s`: from the beam break onset before the poke to the first release after it "
                  "(`RawPokeState` 1 -> 0).\n"
                  "* `final_valve_open_s` (**odor delivery time**): the poke's delivery is the first final-valve "
                  "opening at or after the poke time (1 ms slack), before the next poke, that starts with an odor "
                  "valve open; its duration runs from that opening to the final valve's next closing. The odor "
                  "valve is already open (charged) when the final valve opens and stays open through the "
                  "delivery, so this is the time the final valve and the odor valve are energized together. The "
                  "post-poke line flush (final valve with the vacuum, no odor valve) is not a delivery. NaN when "
                  "the poke delivered no odor.\n"
                  "* `odor_valve` / `odor_name`: the odor valve open at the delivery (the lowest, if several), "
                  "-1 / `none` if no odor was delivered.\n\n"
                  "| Odor valve | Odor | Pokes | Median poke duration | Median delivery |\n|---|---|---|---|---|\n"
                  + odor_rows),
        ("Odor changes", "An odor change is the first poke that delivers a different odor than the last poke that "
                         "delivered one (pokes without a delivery skipped), as in delphi-data "
                         "(`poke_metrics.odor_change_events`): when the mouse first got the new odor. A rule change "
                         "in the control software reaches the port later: the next poke still delivers the odor "
                         "already charged, then the controller charges the new one, and the poke after that "
                         "delivers it. The first row is the odor delivered last before the epoch, stamped at the "
                         "epoch start (+1 ms). The controller starts in a default valve state and charges the first "
                         "odor within a second; that state is never delivered, so it is not a change.\n\n"
                         + ("| Time (Pacific) | Sort time (s) | Odor valve | Odor |\n|---|---|---|---|\n" + change_rows
                            if change_rows else "No odor changes.")
                         + ("\n\n(first 60 rows; all in `_odor_changes`)" if len(change_list) > 60 else "")),
        ("Poke rate", f"`_rate`: a causal exponential-kernel rate every {p['rate_step_s']:g} s over the epoch: "
                      f"rate(t) = 60 · Σ_{{t_i ≤ t}} exp(-(t - t_i) / τ) / τ pokes/min, τ = {p['tau_s']:g} s "
                      f"({p['tau_s'] / 60:g} min). Each poke adds 1/τ and the rate decays with time constant τ; "
                      "only past pokes count, so the rate never anticipates a poke. Computed exactly (a recursive "
                      "filter on the grid, pokes before the grid start included). NaN while the controller was not "
                      "logging. Its `odor_valve` / `odor_name` are the odor delivered last at that time (the last "
                      "odor change at or before it)."),
        ("Controller outages", f"`_controller_outages`: the parts of the epoch without a controller heartbeat "
                               f"(Harp core register 8, 1 Hz) for more than {p['outage_gap_s']:g} s, including "
                               "before the controller started and after it stopped. No pokes can be registered "
                               "there, and the rate is blank. "
                               + (f"In this session: {n_out} outage(s), {_fmt_s(out_s)} in all, the longest "
                                  f"{_fmt_s(longest)}." if info.get("heartbeat", True) else
                                  "**No heartbeat register in this session's data: outages unknown.**")),
        ("Plots", f"`{ctx.stem}.png`: the light state (from this session's luminance), the poke rate and a raster "
                  "of the pokes colored by odor, against sort time. Each odor change: a downward triangle above "
                  "the rate and a thin vertical line, in the new odor's color. Grey: the ephys gaps and filler; "
                  "salmon: the controller was not logging."
                  + (f" `{ctx.stem}_24h.png` (bonhoeffer): one row per day from 13:00 to 13:00 Pacific (the "
                     "20:00-06:00 dark period shaded in the middle), day 1 on top; each row the poke rate on a "
                     "common scale above that day's pokes; odor changes as triangles; ephys gaps and filler "
                     "hatched grey, outages salmon." if ctx.path("_24h.png").exists() else "")),
    ]
    loading = "\n".join([
        "import numpy as np, pandas as pd", "",
        f'pokes = pd.read_parquet("{ctx.stem}.parquet")',
        f'rate = pd.read_parquet("{ctx.stem}_rate.parquet")',
        f'changes = pd.read_parquet("{ctx.stem}_odor_changes.parquet")',
        f'outages = pd.read_parquet("{ctx.stem}_controller_outages.parquet")', "",
        "# Pokes and spikes share the Harp clock: sort_time_s is on the spikes' time base",
        "spike_s = spike_times / sample_rate",
        'delivered = pokes[pokes["odor_valve"] >= 0]',
        '# Odor in effect at each spike (the odor delivered last)',
        'i = np.searchsorted(changes["sort_time_s"], spike_s, side="right") - 1',
        'odor_at_spike = np.where(i >= 0, changes["odor_name"].to_numpy()[np.clip(i, 0, None)], "none")',
    ])
    return Doc(
        summary=("Nose pokes and odor delivery from the Delphi controller over the sort's epoch: one row per "
                 "registered poke, the odor changes, the controller's outages and a continuous poke rate."),
        time_source="the Delphi controller's hardware Harp timestamp of the event",
        files={".parquet": "one row per registered poke",
               ".npy": "the same rows as a NumPy structured array",
               ".png": "light state, poke rate and raster over the epoch, with the odor changes",
               "_24h.png": "one row per day, 13:00-13:00 Pacific (bonhoeffer)",
               "_rate.parquet": f"poke rate every {p['rate_step_s']:g} s, with the odor delivered last",
               "_rate.npy": "the same rows as a NumPy structured array",
               "_odor_changes.parquet": "one row per first delivery of a new odor (first row: the odor at the epoch start)",
               "_odor_changes.npy": "the same rows as a NumPy structured array",
               "_controller_outages.parquet": "one row per span without a controller heartbeat",
               "_controller_outages.npy": "the same rows as a NumPy structured array"},
        sections=sections,
        computation={
            "registers": dict(pokes.REGISTERS),
            "fluidics": {"version": layout.name, "final_valve_bit": layout.final_valve,
                         "odor_valve_bits_from": layout.odor_valve_start},
            "poke": "PokeState = 1 inside a beam break (RawPokeState onset <= poke <= release)",
            "poke_duration_s": "RawPokeState release after the poke minus the onset before it",
            "final_valve_open_s": ("first final-valve rising edge at or after the poke (1 ms slack), before the next "
                                   "poke, with an odor valve open, to the next final-valve falling edge"),
            "odor_change": "first delivery of an odor different from the last delivered (delphi-data convention)",
            "rate": {"kernel": "causal exponential", "formula": "60 * sum_{t_i <= t} exp(-(t - t_i)/tau) / tau",
                     "unit": "pokes/min", "tau_s": p["tau_s"], "step_s": p["rate_step_s"],
                     "blank_during_outages": True},
            "outages": {"source": "heartbeat (register 8)", "gap_s": p["outage_gap_s"]}},
        parameters={k: p[k] for k in ("fluidics_version", "experiment_type", "tau_s", "rate_step_s", "outage_gap_s")}
        | {"odor_mapping": {str(k): v for k, v in mapping.items()}},
        summary_stats={"pokes": int(len(poke_df)), "pokes_with_odor": int((poke_df["odor_valve"] >= 0).sum()),
                       "pokes_dropped_no_beam_break": info.get("pokes_dropped_no_beam_break"),
                       "per_odor": per_odor, "odor_changes": change_list,
                       "controller_outages": n_out, "controller_outage_s": out_s,
                       "longest_controller_outage_s": longest, "heartbeat": info.get("heartbeat", True)},
        loading=loading,
    )


#: Modality name -> its describer; others get :func:`describe_generic`
DESCRIBERS = {"acceleration": describe_acceleration, "luminance": describe_luminance, "poke": describe_poke}


# ── Writing ──────────────────────────────────────────────────────────────────
def _time_section(ctx: Context, doc: Doc) -> str:
    ep = ctx.epoch
    gaps = ep.invalid_intervals_s
    gap_s = float(sum(b - a for a, b in gaps))
    if ep.behavior_clock is not None:
        conv = ("The spikes' clock here was built from the PC's `Seconds`, so each behavior time is converted to it "
                "through the timestamp alignment's `behavior_clock` (points in `../epoch.json`) before "
                "subtracting `clock_start_s`.")
    else:
        conv = ("The spikes are on Harp time too (time base `harp`), so `sort_time_s` = `harp_time_s` − "
                f"`clock_start_s` ({ep.clock_start_s:.6f}).")
    return "\n".join([
        "- `harp_time_s`: Harp time, seconds since 1904-01-01 00:00 UTC, timed in hardware: "
        f"{doc.time_source}. Wall clock: `datetime(1904, 1, 1) + timedelta(seconds=harp_time_s)` is UTC; the "
        "light cycle follows Pacific time.",
        "- `sort_time_s`: seconds since the sort's first ephys sample, on the spikes' time base: Phy spike times "
        f"(`spike_times / sample_rate`) compare with it directly. {conv}",
        "- `in_ephys`: True where the ephys recording has samples; False inside its acquisition gaps and filler. "
        "Behavior keeps recording during those gaps, so the rows exist but have no spikes to compare with.",
        f"- **The epoch** is the sort's span on the spikes' clock: {_harp_times([ep.clock_start_s])[0][0]} to "
        f"{_harp_times([ep.clock_end_s])[0][0]} UTC ({ep.duration_s / 3600:,.1f} h, end exclusive). It has "
        f"{len(gaps)} ephys gap / filler interval(s), {_fmt_s(gap_s)} in all "
        f"({(ep.duration_s - gap_s) / 3600:,.1f} h recorded), listed in `../epoch.json` as `invalid_intervals_s` "
        "(spikes' clock seconds, [start, end)). Rows outside the epoch are dropped.",
        "- Firing rates or other spike measures against this behavior should use only rows with `in_ephys`.",
    ])


def _files_section(ctx: Context, doc: Doc, inventory: dict) -> str:
    lines = ["| File | Shape | Contents |", "|---|---|---|"]
    for name, entry in _ordered(ctx, doc, inventory):
        suffix = name[len(ctx.stem):] if name.startswith(ctx.stem) else None
        contents = doc.files.get(suffix) if suffix is not None else None
        if contents is None:
            contents = {".png": "figure", ".txt": "note"}.get(Path(name).suffix, "")
        if "rows" in entry and "columns" in entry:
            shape = f"{entry['rows']:,} rows × {len(entry['columns'])} columns"
        elif "shape" in entry:
            shape = f"({entry['shape'][0]:,},) structured" if isinstance(entry.get("dtype"), list) else str(tuple(entry["shape"]))
        elif "rows" in entry:
            shape = f"{entry['rows']:,} rows"
        else:
            shape = ""
        lines.append(f"| `{name}` | {shape} | {_md(contents)} |")
    lines.append(f"| `{METADATA}` | | provenance, parameters, epoch, per-segment inputs, summary and checks |")
    return "\n".join(lines)


def _ordered(ctx: Context, doc: Doc, inventory: dict) -> list:
    """The files in the order the describer lists them, others after (by name)."""
    rank = {f"{ctx.stem}{suffix}": i for i, suffix in enumerate(doc.files)}
    return sorted(inventory.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0]))


def _columns_section(ctx: Context, doc: Doc, inventory: dict) -> str:
    from pirouette_data.chronic_behavior import TIME_COLUMNS

    time_cols = {c.name for c in TIME_COLUMNS}
    blocks = ["Every table starts with `harp_time_s`, `sort_time_s` and `in_ephys` (see Time); its own columns:"]
    for name, entry in _ordered(ctx, doc, inventory):
        if not name.endswith(".parquet") or "columns" not in entry:
            continue
        lines = [f"`{name}` (and its `.npy`):", "", "| Column | Type | Unit | Description |", "|---|---|---|---|"]
        for col, meta in entry["columns"].items():
            if col in time_cols:
                continue
            lines.append(f"| `{col}` | {meta.get('dtype', '')} | {_md(meta.get('unit', ''))} | "
                         f"{_md(meta.get('description', ''))} |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _summary_lines(ctx: Context, stats: dict, checks: dict) -> str:
    lines = []
    if stats.get("rows"):
        first, last = stats.get("first_row"), stats.get("last_row")
        lines.append(f"- {stats['rows']:,} rows in the main table, from {first['pacific'][:19].replace('T', ' ')} to "
                     f"{last['pacific'][:19].replace('T', ' ')} Pacific.")
        if "fraction_in_ephys" in stats:
            lines.append(f"- {stats['fraction_in_ephys']:.1%} of rows during ephys recording (`in_ephys`).")
    seg_data = sum(1 for s in ctx.segments if s.get("rows"))
    lines.append(f"- Built from {seg_data} segment(s) with data and {len(ctx.segments) - seg_data} without "
                 "(segments are blocks of whole Harp hours, concatenated in order).")
    if checks:
        ok = checks.get("harp_time_s_in_order") and not checks.get("rows_outside_epoch")
        lines.append(f"- Checks: rows in time order and inside the epoch: {'yes' if ok else 'NO'} "
                     f"({checks.get('rows_out_of_order', 0)} out of order, {checks.get('rows_outside_epoch', 0)} "
                     f"outside, {checks.get('rows_with_repeated_harp_time', 0)} repeated times).")
    for note in ctx.info.get("notes", []) or []:
        lines.append(f"- Note: {note}")
    return "\n".join(lines)


def write_modality_docs(folder: Path, modality: str, epoch, params: dict, *, parts=(), empty=(),
                        plot_info: dict | None = None, num_segments: int | None = None,
                        segment_hours: int | None = None, runtime_s: float | None = None) -> tuple[Path, Path]:
    """README.md and metadata.json in a modality folder, after the collector wrote it.

    *parts* / *empty* are the segment parts and empty markers it was built from
    (per-segment inputs); *plot_info* is what the modality's plot returned.
    """
    from pirouette_data.chronic_behavior import read_metadata

    folder = Path(folder)
    session = epoch.session_name
    main = folder / f"{session}_{modality}.parquet"
    info = read_metadata(main).get("pirouette:info", {}) if main.exists() else {}
    stats, checks = table_stats(main, epoch) if main.exists() else ({"rows": 0}, {})
    ctx = Context(session, modality, folder, epoch, dict(params), info, dict(plot_info or {}), stats,
                  segment_inputs(parts, empty))
    if num_segments is not None and len(ctx.segments) < num_segments:
        checks["segments_missing"] = num_segments - len(ctx.segments)
    inventory = file_inventory(folder)

    if main.exists():
        try:
            doc = DESCRIBERS.get(modality, describe_generic)(ctx)
        except Exception as exc:  # the docs must never stop the collector
            log.warning(f"\t{modality}: description failed ({exc}); generic README written")
            doc = describe_generic(ctx)
    else:
        doc = Doc(summary=f"No `{modality}` samples in any of the {num_segments or len(ctx.segments)} segment(s) "
                          "of this session.", time_source="", files={}, sections=[], computation={},
                  parameters={})

    # README.md
    md = [f"# {session}: {modality}", "", doc.summary + " All tables are Parquet with a NumPy (`.npy`) copy holding "
          "the same rows and columns; every table starts with `harp_time_s`, `sort_time_s`, `in_ephys`. "
          f"`{METADATA}` holds the provenance (software versions, Code Ocean run, parameters, epoch, each "
          "segment's inputs) and the checks.", ""]
    if main.exists():
        md += ["## This session", "", _summary_lines(ctx, stats, checks), "", "## Time", "", _time_section(ctx, doc),
               "", "## Files", "", _files_section(ctx, doc, inventory), "", "## Columns", "",
               _columns_section(ctx, doc, inventory), ""]
        for heading, body in doc.sections:
            md += [f"## {heading}", "", body, ""]
        md += ["## Parameters", "", "| Parameter | Value |", "|---|---|"]
        md += [f"| `{k}` | {_md(json.dumps(v) if not isinstance(v, str) else v)} |" for k, v in doc.parameters.items()]
        md += ["", "Set in the chronic behavior dispatch (`params.json`), overridable in the collector "
               "(`--params`); the values used are in `metadata.json` (`parameters`).", ""]
        if doc.loading:
            md += ["## Loading", "", "```python", doc.loading, "```", ""]
    md += ["## Provenance", "", f"Written by the {TOOL} ({REPOSITORY}, module `pirouette_data.chronic_behavior`), "
           f"version {tool_version()}. The code that computed every column is in that package at that commit.", ""]
    readme = folder / README
    readme.write_text("\n".join(md), encoding="utf-8")

    # metadata.json
    metadata = {
        "export": export_block(runtime_s),
        "software": software_versions(),
        "codeocean": codeocean_context(),
        "session": {"session_name": session, "session_s3_path": epoch.session_s3_path,
                    "recording_names": epoch.recording_names, "alignment_file": epoch.source},
        "epoch": {**epoch.to_dict(behavior_clock=False), "duration_s": epoch.duration_s,
                  "ephys_gap_s": float(sum(b - a for a, b in epoch.invalid_intervals_s)),
                  "file": "../epoch.json (with the behavior_clock points, if any)"},
        "modality": {"name": modality, "description": doc.summary, "harp_time_s": doc.time_source,
                     "described_by": DESCRIBERS.get(modality, describe_generic).__name__},
        "parameters": {"used": doc.parameters, "given": dict(params)},
        "segments": {"segment_hours": segment_hours, "num_segments": num_segments, "inputs": ctx.segments},
        "files": {name: {**entry, "contents": doc.files.get(name[len(ctx.stem):], "")}
                  for name, entry in _ordered(ctx, doc, inventory)},
        "computation": doc.computation,
        "summary": {**stats, **doc.summary_stats, "plot": ctx.plot_info, "table_info": info},
        "checks": checks,
    }
    meta_path = folder / METADATA
    meta_path.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")
    return readme, meta_path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def write_session_readme(session_folder: Path, epoch, modalities: dict[str, dict]) -> Path:
    """``<session>/README.md``: the session's modalities, each with its folder's README.

    *modalities*: {name: {"rows": n, ...}} as the collector's summary has them.
    """
    session_folder = Path(session_folder)
    gap_s = float(sum(b - a for a, b in epoch.invalid_intervals_s))
    md = [f"# {epoch.session_name}: chronic behavior", "",
          "Behavior streams over the spike sort's epoch, on the spikes' time base. Each modality has its own "
          "folder with a `README.md` (files, columns, how every value was computed, how to load them) and a "
          "`metadata.json` (provenance, parameters, checks).", "",
          f"- Epoch: {_harp_times([epoch.clock_start_s])[0][0]} to {_harp_times([epoch.clock_end_s])[0][0]} UTC, "
          f"{epoch.duration_s / 3600:,.1f} h; {len(epoch.invalid_intervals_s)} ephys gap / filler interval(s), "
          f"{_fmt_s(gap_s)} in all (`epoch.json`).",
          f"- Source: `{epoch.session_s3_path}`", "",
          "| Modality | Rows | What it is |", "|---|---|---|"]
    for name, s in modalities.items():
        what = {"acceleration": "head-mounted BNO055 acceleration (about 100 Hz)",
                "luminance": "camera luminance and the fitted light cycle",
                "poke": "nose pokes, odor deliveries and changes, poke rate"}.get(name, "")
        md.append(f"| [`{name}/`]({name}/{README}) | {s.get('rows', 0):,} | {what} |")
    md += ["", "Every table starts with `harp_time_s` (hardware Harp time, s since 1904-01-01 UTC), `sort_time_s` "
           "(s since the sort's first ephys sample: Phy time, `spike_times / sample_rate`) and `in_ephys` (False "
           "in the ephys gaps and filler). `../chronic_behavior_summary.json` has the row counts of every session.",
           "", f"Written by the {TOOL}, version {tool_version()}.", ""]
    path = session_folder / README
    path.write_text("\n".join(md), encoding="utf-8")
    return path
