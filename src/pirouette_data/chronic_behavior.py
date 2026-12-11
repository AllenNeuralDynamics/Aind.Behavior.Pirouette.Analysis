"""Behavior streams on the spike-sorting epoch, for the chronic behavior pipeline.

Pipeline (Code Ocean)::

    chronic job dispatch -> timestamp alignment -> chronic behavior dispatch
        -> chronic behavior (one instance per segment, flatten) -> chronic behavior collector

* **Epoch.** The sort's span on the spikes' clock, from the timestamp alignment's
  ``timestamps_<recording>.json``: from the clock time of the sort's first ephys
  sample (``clock_start_s``) to just after its last (end exclusive), plus the
  ephys gaps and filler inside it.
* **Time base.** Every stream is on the rig's one Harp clock (the White Rabbit
  master), timed in hardware:

  - ephys (the alignment's time base "harp", its default): each sample's ONIX
    clock mapped through the Harp sync rows, ``Value.Clock`` latched at each
    ``Value.HarpTime`` second;
  - acceleration (BNO055, on the ONIX headstage): each sample's own
    ``Value.Clock`` through the same sync rows (parameter ``time``, default
    ``"onix_clock"``), so it lands exactly on the spikes' clock;
  - luminance (camera): the Output Expander's timestamp of the frame's trigger;
  - poke (Delphi controller): the controller's own Harp timestamp of each
    register event (poke, beam break, valve state).

  The files' ``Seconds`` columns are the Harp time the PC attached when it
  handled each row: the same clock, late by a delay that differs per stream (for
  the ONIX sync rows typically 10-20 ms, seconds in some hours). When the spikes'
  clock is built from them (the zarr's times_seg0, or the alignment's time base
  "seconds"), the alignment's ``behavior_clock`` converts each behavior sample to
  it (Harp time -> ephys frame -> the clock_s the spike times use). Either way
  samples are kept or dropped against the epoch and timed from the same origin
  as the spikes.
* **Segments.** The behavior files are hourly (``<Name>_<YYYY-MM-DDTHH-MM-SS>``,
  the Harp hour in UTC); each file's samples lie within its hour. Segments are
  blocks of whole hours, so each file belongs to exactly one segment, by the hour
  in its name. Samples are only cropped at the two ends of the epoch.
* **Modalities.** The chronic behavior capsule computes each modality's rows for
  one segment (:meth:`Modality.compute_segment`) and writes them flat in its
  results, ``<session>_<modality>_segment<NNNN>.parquet``. The collector, per
  modality found in those names: lists the segment parts in segment order
  (:func:`segment_parts`), concatenates them into the modality's folder
  (:func:`concatenate_segments`), applies the modality's own step to the whole
  table (:meth:`Modality.finalize`; luminance: normalization and the light state;
  poke: the poke table, odor changes and poke rate) and plots it
  (:meth:`Modality.plot`), in :attr:`Modality.order` (poke after luminance, whose
  light state its plot shows). Parts of a modality with no registered
  class get the generic steps: no finalize, an envelope plot.

Table format (every modality, parquet and npy alike)
----------------------------------------------------
Rows are samples in time order. The first three columns are common:

``harp_time_s`` (float64)
    Harp time, seconds since 1904-01-01 UTC, timed in hardware (see Time base).
``sort_time_s`` (float64)
    Seconds since the sort's first ephys sample, on the spikes' time base:
    ``epoch.to_clock(harp_time_s) - clock_start_s``. This is the time base of a
    Phy export in clock ticks (``time_base`` kind ``elapsed_ticks`` in
    ``params.py``): Phy time = ``spike_times / sample_rate``.
``in_ephys`` (bool)
    True where the ephys recording has samples (outside its gaps and filler).

``harp_time_s`` stays Harp time whatever the spikes' clock (for wall-clock time
and the light cycle).

The modality's columns follow, named ``<quantity>_<unit>`` (``_m_s2`` = m/s^2,
no suffix = unitless). The ``.npy`` is a structured array with the same fields
(``np.load(path)["harp_time_s"]``); the parquet stores each column's label, unit
and description in its schema metadata (key ``pirouette:columns``) along with the
epoch (``pirouette:epoch``).
"""

from __future__ import annotations

import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
HARP_EPOCH = datetime(1904, 1, 1)
SECONDS_PER_HOUR = 3600.0

#: Behavior job json written by the dispatch (one per segment); the chronic
#: behavior capsule copies it to its results so the collector has every
#: segment's parameters and epoch.
JOB_PREFIX = "behavior_job_"
PART_SUFFIX = ".parquet"
EMPTY_SUFFIX = "_EMPTY.txt"

log = logging.getLogger(__name__)


# ── Columns ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # numpy dtype string, or "str"
    label: str
    unit: str
    description: str


TIME_COLUMNS = (
    Column("harp_time_s", "float64", "Harp time", "s",
           "Harp clock, seconds since 1904-01-01 UTC, timed in hardware (acceleration: the sample's "
           "ONIX Value.Clock through the Harp sync rows' Value.HarpTime; luminance: the Output "
           "Expander timestamp of the frame's trigger; poke: the Delphi controller's event timestamp)"),
    Column(
        "sort_time_s", "float64", "Sort time", "s",
        "Seconds since the sort's first ephys sample, on the spikes' time base: harp_time_s "
        "converted to the spikes' clock (epoch behavior_time_base), minus epoch clock_start_s; "
        "Phy time (spike_times / sample_rate) of a Phy export in clock ticks",
    ),
    Column(
        "in_ephys", "bool", "In ephys", "",
        "True where the ephys recording has samples: outside its acquisition gaps and filler",
    ),
)


def columns_metadata(columns) -> dict:
    return {c.name: {"label": c.label, "unit": c.unit, "description": c.description, "dtype": c.dtype}
            for c in columns}


# ── Epoch ────────────────────────────────────────────────────────────────────
@dataclass
class Epoch:
    """The sort's span on the spikes' clock (end exclusive) and its ephys gaps.

    The clock is the timestamp alignment's ``clock_s``: the time base of the spike
    times. Behavior samples are on hardware Harp time; :meth:`to_clock` converts
    them to the spikes' clock with the alignment's ``behavior_clock`` (present
    when the spikes' clock is built from Seconds), and is the identity otherwise
    (time base harp: the spikes are on Harp time too).
    ``harp_start_s`` / ``harp_end_s`` are the epoch's ends in Harp time, which
    pick the hourly behavior files.
    """

    session_name: str
    session_s3_path: str
    sampling_frequency: float
    clock_start_s: float
    clock_end_s: float  # exclusive: one sample after the sort's last
    invalid_intervals_s: list = field(default_factory=list)  # [[start, end), ...] spikes' clock s
    recording_names: list = field(default_factory=list)
    source: str = ""
    behavior_time_base: str = "harp"  # "spikes": behavior converted with behavior_clock
    harp_start_s: float | None = None
    harp_end_s: float | None = None  # exclusive
    behavior_clock: dict | None = None  # {"harp_s": [...], "clock_s": [...]}

    @property
    def duration_s(self) -> float:
        return self.clock_end_s - self.clock_start_s

    @property
    def harp_bounds(self) -> tuple[float, float]:
        """The epoch's ends in Harp time (the behavior files' clock)."""
        start = self.clock_start_s if self.harp_start_s is None else self.harp_start_s
        end = self.clock_end_s if self.harp_end_s is None else self.harp_end_s
        return start, end

    def to_clock(self, harp_s) -> np.ndarray:
        """Behavior Harp time to the spikes' clock (identity on the Harp time base).

        Linear between the behavior_clock points; before the first and after the
        last, offset by the first and last point (Harp and clock run at the same rate).
        """
        harp_s = np.asarray(harp_s, dtype="float64")
        if self.behavior_clock is None:
            return harp_s
        h = np.asarray(self.behavior_clock["harp_s"], dtype="float64")
        c = np.asarray(self.behavior_clock["clock_s"], dtype="float64")
        out = np.interp(harp_s, h, c)
        before, after = harp_s < h[0], harp_s > h[-1]
        out[before] = harp_s[before] - h[0] + c[0]
        out[after] = harp_s[after] - h[-1] + c[-1]
        return out

    def in_epoch(self, harp_s) -> np.ndarray:
        """Behavior samples (Harp time) inside the epoch, on the spikes' clock."""
        clock = self.to_clock(harp_s)
        return (clock >= self.clock_start_s) & (clock < self.clock_end_s)

    def sort_time(self, harp_s) -> np.ndarray:
        """Sort time (s since the sort's first ephys sample) of behavior Harp times."""
        return self.to_clock(harp_s) - self.clock_start_s

    def in_ephys(self, harp_s) -> np.ndarray:
        """Behavior samples (Harp time) where the ephys recording has samples."""
        clock = self.to_clock(harp_s)
        inside = (clock >= self.clock_start_s) & (clock < self.clock_end_s)
        if self.invalid_intervals_s:
            bounds = np.asarray(self.invalid_intervals_s, dtype="float64")
            i = np.searchsorted(bounds[:, 0], clock, side="right") - 1
            in_gap = (i >= 0) & (clock < bounds[np.clip(i, 0, None), 1])
            inside &= ~in_gap
        return inside

    def invalid_sort_time(self) -> list[tuple[float, float]]:
        """The ephys gaps and filler, in sort time."""
        return [(a - self.clock_start_s, b - self.clock_start_s) for a, b in self.invalid_intervals_s]

    def to_dict(self, behavior_clock: bool = True) -> dict:
        """As a dict. ``behavior_clock=False`` leaves out the conversion points
        (thousands; kept in the jobs and epoch.json, not in table metadata)."""
        d = asdict(self)
        d["clock_start_iso"] = harp_iso(self.clock_start_s)
        d["clock_end_iso"] = harp_iso(self.clock_end_s)
        if not behavior_clock and d["behavior_clock"] is not None:
            d["behavior_clock"] = {"num_points": len(self.behavior_clock["harp_s"]),
                                   "in": "epoch.json and the behavior jobs"}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Epoch":
        keys = cls.__dataclass_fields__
        epoch = cls(**{k: v for k, v in d.items() if k in keys})
        if epoch.behavior_clock is not None and "harp_s" not in epoch.behavior_clock:
            raise ValueError("this epoch has no behavior_clock points (table metadata keeps a "
                             "summary only): read it from epoch.json or a behavior job")
        return epoch


def harp_iso(seconds: float) -> str:
    return (HARP_EPOCH + pd.Timedelta(seconds=float(seconds))).isoformat()


def _merge(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def epoch_from_alignment(ts: dict, session_name: str, session_s3_path: str, source: str = "") -> Epoch:
    """Epoch from a timestamp alignment ``timestamps_<recording>.json``.

    Gaps and filler become invalid intervals the same way the Phy export makes
    them: a gap spans from one sample after its last frame to its next frame, a
    filler region from its first to one sample after its last frame.

    The file's ``behavior_clock``, when it has one (time base other than harp),
    converts behavior Harp time to the spikes' clock. Without it behavior Harp time
    is used as is: right for the harp time base, where the spikes' clock is Harp
    time; with ``behavior_time_base`` "harp" (no conversion could be made) or an
    older file, it can differ from a times_seg0 clock (see :func:`dispatch`).
    """
    if not ts.get("has_timestamps"):
        raise ValueError(f"{source or 'the timestamps file'} has no timestamps (the raw zarr has none)")
    fs = float(ts["sampling_frequency"])
    frames = np.asarray(ts["mapping"]["pipeline_frame"], dtype="float64")
    clock = np.asarray(ts["mapping"]["clock_s"], dtype="float64")

    def clock_at(f):
        return float(np.interp(f, frames, clock))

    invalid = []
    for gap in ts.get("gaps", []):
        p = gap["pipeline_frame"]
        invalid.append([clock_at(p - 1) + 1 / fs, clock_at(p)])
    for region in ts.get("filler_regions", []):
        invalid.append([clock_at(region["pipeline_start"]), clock_at(region["pipeline_end"] - 1) + 1 / fs])
    base, behavior_clock, harp_start, harp_end = ts.get("behavior_time_base", "harp"), None, None, None
    if base not in ("spikes", "harp"):
        raise ValueError(f"{source or 'the timestamps file'}: unknown behavior_time_base {base!r}")
    if "behavior_clock" in ts:
        bc = ts["behavior_clock"]
        behavior_clock = {"harp_s": list(bc["harp_s"]), "clock_s": list(bc["clock_s"])}
        harp_start, harp_end = float(bc["harp_start_s"]), float(bc["harp_end_s"]) + 1 / fs
    return Epoch(
        session_name=session_name,
        session_s3_path=session_s3_path.rstrip("/"),
        sampling_frequency=fs,
        clock_start_s=float(ts["clock_start_s"]),
        clock_end_s=float(ts["clock_end_s"]) + 1 / fs,
        invalid_intervals_s=_merge(invalid),
        recording_names=[ts.get("recording_name", "")],
        source=source,
        behavior_time_base=base,
        harp_start_s=harp_start,
        harp_end_s=harp_end,
        behavior_clock=behavior_clock,
    )


def spikes_on_harp_time(ts: dict) -> bool:
    """Whether a timestamps file's clock_s is Harp time (time base harp, or an older
    file computed from the ONIX clock through Value.HarpTime)."""
    if "time_base" in ts:
        return ts["time_base"] == "harp"
    source = ts.get("timestamp_source", {})
    return source.get("kind") == "onix_clock" and source.get("time_column", "Value.HarpTime") == "Value.HarpTime"


# ── Segments: blocks of whole Harp hours ─────────────────────────────────────
def segment_windows(epoch: Epoch, segment_hours: int) -> list[tuple[float, float]]:
    """[(files_from_s, files_to_s)): the files whose hour starts in each segment.

    In Harp time (the files are named by their Harp hour): the first segment
    starts at the Harp hour containing the epoch start, the last ends at the epoch
    end.
    """
    if segment_hours < 1 or int(segment_hours) != segment_hours:
        raise ValueError(f"segment_hours must be a whole number >= 1, got {segment_hours}")
    step = segment_hours * SECONDS_PER_HOUR
    start, end = epoch.harp_bounds
    first = math.floor(start / SECONDS_PER_HOUR) * SECONDS_PER_HOUR
    edges = list(np.arange(first, end, step)) + [end]
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


_STAMP_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})\.[A-Za-z0-9]+$")


def file_hour_harp_s(name: str) -> float | None:
    """Harp seconds of the hour in an hourly file name (``None`` if absent)."""
    match = _STAMP_RE.search(name)
    if match is None:
        return None
    stamp = datetime.strptime(match.group(1), "%Y-%m-%dT%H-%M-%S")
    return (stamp - HARP_EPOCH).total_seconds()


def files_in_window(sources, window: tuple[float, float]) -> list[str]:
    """Sources (names ending in ``_<hour>.<ext>``) whose hour starts in the window."""
    lo, hi = window
    picked = []
    for s in sources:
        t = file_hour_harp_s(str(s))
        if t is not None and lo <= t < hi:
            picked.append(s)
    return sorted(picked, key=lambda s: file_hour_harp_s(str(s)))


def part_name(session_name: str, modality: str, segment_index: int) -> str:
    """``<session>_<modality>_segment<NNNN>``: one segment's part file, no extension."""
    return f"{session_name}_{modality}_segment{segment_index:04d}"


def segment_index_of(name: str) -> int:
    m = re.search(r"_segment(\d+)", name)
    return int(m.group(1)) if m else -1


# ── Tables: parquet + structured npy ─────────────────────────────────────────
def _schema(columns, metadata: dict):
    import pyarrow as pa

    types = {"float64": pa.float64(), "float32": pa.float32(), "bool": pa.bool_(), "int64": pa.int64(),
             "int8": pa.int8(), "str": pa.string()}
    fields = [pa.field(c.name, types[c.dtype]) for c in columns]
    return pa.schema(fields, metadata={k: json.dumps(v) for k, v in metadata.items()})


def _npy_dtype(columns, str_width: int = 64):
    return np.dtype([(c.name, f"U{str_width}" if c.dtype == "str" else c.dtype) for c in columns])


def table_metadata(columns, epoch: Epoch, modality: str, extra: dict | None = None) -> dict:
    meta = {
        "pirouette:format_version": FORMAT_VERSION,
        "pirouette:modality": modality,
        "pirouette:columns": columns_metadata(columns),
        "pirouette:epoch": epoch.to_dict(behavior_clock=False),
    }
    if extra:
        meta["pirouette:info"] = extra
    return meta


def read_metadata(parquet_path: Path) -> dict:
    """The ``pirouette:*`` schema metadata of a part or table."""
    import pyarrow.parquet as pq

    raw = pq.read_schema(parquet_path).metadata or {}
    return {k.decode(): json.loads(v) for k, v in raw.items() if k.startswith(b"pirouette:")}


def columns_of(parquet_path: Path) -> list[Column]:
    """The columns of a part or table, from its schema and metadata."""
    import pyarrow.parquet as pq

    schema = pq.read_schema(parquet_path)
    meta = read_metadata(parquet_path).get("pirouette:columns", {})
    return [Column(n, meta.get(n, {}).get("dtype") or _arrow_dtype(schema.field(n).type),
                   meta.get(n, {}).get("label", n), meta.get(n, {}).get("unit", ""),
                   meta.get(n, {}).get("description", "")) for n in schema.names]


def _arrow_dtype(t) -> str:
    return {"double": "float64", "float": "float32", "bool": "bool", "int64": "int64", "int8": "int8",
            "string": "str", "large_string": "str"}.get(str(t), "float64")


def write_part(df: pd.DataFrame, path: Path, columns, epoch: Epoch, modality: str, extra=None) -> Path:
    """One segment's rows as parquet (the collector concatenates these)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _schema(columns, table_metadata(columns, epoch, modality, extra))
    table = pa.Table.from_pandas(df[[c.name for c in columns]], schema=schema, preserve_index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


@dataclass
class Table:
    """A finished modality table: its parquet and npy, same rows and columns."""

    parquet_path: Path
    npy_path: Path
    rows: int
    columns: list

    def read(self, columns=None) -> pd.DataFrame:
        return pd.read_parquet(self.parquet_path, columns=columns)

    def iter_blocks(self, columns, rows_per_block: int = 5_000_000):
        """The table in blocks of rows, in order (memory holds one block)."""
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(self.parquet_path).iter_batches(rows_per_block, columns=columns):
            yield batch.to_pandas()

    def metadata(self) -> dict:
        return read_metadata(self.parquet_path)


class TableWriter:
    """Final parquet + structured npy, written block by block.

    The npy is preallocated (``num_rows`` known in advance), so tables larger
    than memory are written without ever holding them whole.
    """

    def __init__(self, stem: Path, columns, num_rows: int, metadata: dict):
        import pyarrow.parquet as pq

        self.columns = list(columns)
        self.parquet_path = stem.parent / f"{stem.name}.parquet"
        self.npy_path = stem.parent / f"{stem.name}.npy"
        self.schema = _schema(self.columns, metadata)
        self._pq = pq.ParquetWriter(self.parquet_path, self.schema)
        self._npy = np.lib.format.open_memmap(self.npy_path, mode="w+", dtype=_npy_dtype(self.columns),
                                              shape=(num_rows,))
        self.rows = 0

    def write(self, df: pd.DataFrame) -> None:
        import pyarrow as pa

        df = df[[c.name for c in self.columns]]
        self._pq.write_table(pa.Table.from_pandas(df, schema=self.schema, preserve_index=False))
        n = len(df)
        for c in self.columns:
            self._npy[c.name][self.rows: self.rows + n] = df[c.name].to_numpy()
        self.rows += n

    def close(self) -> Table:
        self._pq.close()
        self._npy.flush()
        del self._npy
        return Table(self.parquet_path, self.npy_path, self.rows, self.columns)


def write_table(df: pd.DataFrame, stem: Path, columns, metadata: dict) -> Table:
    """A whole (small) table as parquet + npy at *stem*."""
    writer = TableWriter(stem, columns, len(df), metadata)
    writer.write(df)
    return writer.close()


# ── Collector steps ──────────────────────────────────────────────────────────
def find_files(root: Path, pattern: str) -> list[Path]:
    """Files matching *pattern* in root and one folder down."""
    found = {}
    for base in [root] + sorted(p for p in root.iterdir() if p.is_dir()):
        for p in sorted(base.glob(pattern)):
            if p.is_file():
                found.setdefault(p.name, p)
    return list(found.values())


def load_segment_jobs(data_dir: Path) -> dict[str, list[dict]]:
    """{session: [segment jobs, in segment order]} from the job copies in data_dir."""
    jobs: dict[str, list[dict]] = {}
    for p in find_files(data_dir, f"{JOB_PREFIX}*.json"):
        job = json.loads(p.read_text())
        jobs.setdefault(job["session_name"], []).append(job)
    return {s: sorted(j, key=lambda job: job["segment_index"]) for s, j in jobs.items()}


_PART_RE = re.compile(rf"_segment(\d+)({re.escape(PART_SUFFIX)}|{re.escape(EMPTY_SUFFIX)})$")


def segment_parts(data_dir: Path, session_name: str) -> dict[str, tuple[list[Path], list[Path]]]:
    """{modality: (parts, empty-segment markers)} of one session, each in segment order.

    The chronic behavior capsule writes its parts flat in its results:
    ``<session>_<modality>_segment<NNNN>.parquet`` or ``..._EMPTY.txt``. The
    modality is the name between the session and ``_segment``. Searched in
    data_dir and one folder down.
    """
    prefix = f"{session_name}_"
    found: dict[str, tuple[dict, dict]] = {}
    for pattern in (f"{prefix}*_segment*{PART_SUFFIX}", f"{prefix}*_segment*{EMPTY_SUFFIX}"):
        for p in find_files(data_dir, pattern):
            m = _PART_RE.search(p.name)
            if m is None:
                continue
            modality = p.name[len(prefix): m.start()]
            parts, empty = found.setdefault(modality, ({}, {}))
            (parts if m.group(2) == PART_SUFFIX else empty)[int(m.group(1))] = p
    return {name: ([parts[i] for i in sorted(parts)], [empty[i] for i in sorted(empty)])
            for name, (parts, empty) in sorted(found.items())}


def concatenate_segments(parts: list[Path], stem: Path, epoch: Epoch, sum_info=()) -> Table:
    """Segment parts, in segment order, into one parquet + npy at *stem*.

    Segments are consecutive blocks of hours and each part is in time order, so
    appending the parts in segment order gives the whole epoch in time order (a
    part that starts before the previous one ended is sorted and reported). The
    columns are the parts' own. Written one part at a time: memory holds one
    segment. The table's ``pirouette:info`` is the first part's, with the
    counters named in *sum_info* summed over all parts.
    """
    import pyarrow.parquet as pq

    columns = columns_of(parts[0])
    meta = read_metadata(parts[0])
    meta["pirouette:epoch"] = epoch.to_dict(behavior_clock=False)
    info = {k: v for k, v in meta.get("pirouette:info", {}).items() if k != "files"}  # files: one segment's
    if sum_info:
        infos = [read_metadata(p).get("pirouette:info", {}) for p in parts]
        info.update({k: sum(int(i.get(k) or 0) for i in infos) for k in sum_info})
    meta["pirouette:info"] = {**info, "num_segments_with_data": len(parts)}
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    stem.parent.mkdir(parents=True, exist_ok=True)
    writer = TableWriter(stem, columns, total, meta)
    last = -np.inf
    for path in parts:
        df = pd.read_parquet(path)
        if len(df) and df["harp_time_s"].iloc[0] < last:
            log.warning(f"\t{path.name} starts before the previous segment ends: sorted")
            df = df.sort_values("harp_time_s", kind="stable")
        writer.write(df)
        if len(df):
            last = df["harp_time_s"].iloc[-1]
    return writer.close()


# ── Plots (x axis: sort time, seconds) ───────────────────────────────────────
def _format_seconds_axis(ax, label="Sort time (s)"):
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel(label)


def _shade(ax, intervals, color, alpha=0.5, label=None):
    for i, (a, b) in enumerate(intervals):
        ax.axvspan(a, b, facecolor=color, edgecolor=color, alpha=alpha, lw=0.8, zorder=0,
                   label=label if i == 0 else None)


class Envelope:
    """Per-pixel-column min and max of a time series: every sample drawn, at any length."""

    def __init__(self, t0: float, t1: float, num_pixels: int, channels):
        self.t0, self.span = t0, max(t1 - t0, 1e-9)
        self.n = num_pixels
        self.lo = {c: np.full(num_pixels, np.inf) for c in channels}
        self.hi = {c: np.full(num_pixels, -np.inf) for c in channels}

    def add(self, t: np.ndarray, values: dict) -> None:
        if not len(t):
            return
        px = np.clip(((t - self.t0) / self.span * self.n).astype(np.int64), 0, self.n - 1)
        order = np.argsort(px, kind="stable")
        px = px[order]
        starts = np.flatnonzero(np.r_[True, px[1:] != px[:-1]])
        idx = px[starts]
        for c, v in values.items():
            v = np.asarray(v, dtype="float64")[order]
            self.lo[c][idx] = np.minimum(self.lo[c][idx], np.minimum.reduceat(v, starts))
            self.hi[c][idx] = np.maximum(self.hi[c][idx], np.maximum.reduceat(v, starts))

    def x(self) -> np.ndarray:
        return self.t0 + (np.arange(self.n) + 0.5) / self.n * self.span

    def band(self, c):
        lo, hi = self.lo[c].copy(), self.hi[c].copy()
        empty = ~np.isfinite(lo)
        lo[empty] = np.nan
        hi[empty] = np.nan
        return lo, hi


def _sample_gaps(t: np.ndarray, gap_s: float, prev_t: float | None):
    """[(start, end)] where consecutive samples are more than gap_s apart."""
    if not len(t):
        return [], prev_t
    tt = np.r_[prev_t, t] if prev_t is not None else t
    hit = np.flatnonzero(np.diff(tt) > gap_s)
    return [(float(tt[i]), float(tt[i + 1])) for i in hit], float(t[-1])


def _edge_gaps(first_t: float | None, last_t: float | None, duration_s: float, gap_s: float):
    """No-sample spans between the epoch's ends and the first / last sample (sort time)."""
    if first_t is None:
        return [(0.0, duration_s)]
    edges = []
    if first_t > gap_s:
        edges.append((0.0, first_t))
    if duration_s - last_t > gap_s:
        edges.append((last_t, duration_s))
    return edges


def plot_envelope(table: Table, epoch: Epoch, path: Path, channels=None, title: str | None = None,
                  day_night_strip: bool = False, gap_s: float = 1.0, num_pixels: int = 4000) -> dict:
    """One panel per channel, every sample drawn, read from the finished table.

    The x axis (sort time, 0 to the epoch's length) is cut into *num_pixels*
    columns; each column shows the band from the lowest to the highest sample in
    it. The table is read block by block, so this works at any length. Salmon: no
    samples for more than *gap_s* (including before the first and after the last
    sample); grey: the ephys gaps and filler. Returns the sample gaps found.
    """
    import matplotlib.pyplot as plt

    colinfo = {c.name: c for c in table.columns}
    if channels is None:
        skip = {c.name for c in TIME_COLUMNS}
        channels = [c.name for c in table.columns if c.name not in skip and c.dtype not in ("str", "bool")]

    # 1. One pass over the table: per-column min / max, and the sample gaps
    env = Envelope(0.0, epoch.duration_s, num_pixels, channels)
    gaps, first_t, prev_t = [], None, None
    for block in table.iter_blocks(["sort_time_s", *channels]):
        t = block["sort_time_s"].to_numpy()
        if first_t is None and len(t):
            first_t = float(t[0])
        env.add(t, {c: block[c].to_numpy() for c in channels})
        new_gaps, prev_t = _sample_gaps(t, gap_s, prev_t)
        gaps += new_gaps
    gaps += _edge_gaps(first_t, prev_t, epoch.duration_s, gap_s)

    # 2. The figure: optional day/night strip, then one panel per channel
    n = len(channels) + (1 if day_night_strip else 0)
    ratios = ([0.2] if day_night_strip else []) + [1] * len(channels)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(16, 2.0 + 1.8 * len(channels)),
                             gridspec_kw={"height_ratios": ratios}, constrained_layout=True)
    axes = np.atleast_1d(axes)
    panels = axes[1:] if day_night_strip else axes
    if day_night_strip:
        _day_night_strip(axes[0], epoch)
    axes[0].set_title(title or f"{epoch.session_name}: {table.parquet_path.stem}")
    x = env.x()
    for ax, c in zip(panels, channels):
        _shade(ax, gaps, "salmon", label="No samples")
        _shade(ax, epoch.invalid_sort_time(), "0.75", alpha=0.6, label="Ephys gap / filler")
        lo, hi = env.band(c)
        ax.fill_between(x, lo, hi, color="black", lw=0, step="mid")
        info = colinfo.get(c)
        unit = f"\n({info.unit})" if info and info.unit else ""
        ax.set_ylabel(f"{info.label if info else c}{unit}")
        ax.spines[["top", "right"]].set_visible(False)
    if gaps or epoch.invalid_intervals_s:
        panels[0].legend(loc="upper right", frameon=False, fontsize=8)
    panels[-1].set_xlim(0, epoch.duration_s)
    _format_seconds_axis(panels[-1])
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {"gaps": len(gaps), "gap_total_s": float(sum(b - a for a, b in gaps))}


def _day_night_strip(ax, epoch: Epoch, dawn_h=6.0, dusk_h=20.0, ramp_h=0.5):
    """Nominal lights on/off (Pacific time of day) above the panels."""
    from pirouette_data.ingestion import harp_to_datetime

    t = np.linspace(0, epoch.duration_s, 2000)
    when = pd.DatetimeIndex(harp_to_datetime(pd.Series(epoch.clock_start_s + t)))
    tod = np.asarray(when.hour + when.minute / 60 + when.second / 3600, dtype="float64")
    day = np.clip((tod - dawn_h) / ramp_h, 0, 1) * np.clip(1 - (tod - dusk_h) / ramp_h, 0, 1)
    rgb = day[:, None] * np.array([1.0, 0.88, 0.25]) + (1 - day[:, None]) * np.array([0.25, 0.25, 0.25])
    ax.imshow(rgb[np.newaxis], aspect="auto", extent=[0, epoch.duration_s, 0, 1], origin="lower")
    ax.set_yticks([])
    ax.tick_params(bottom=False, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)


# ── Modalities ───────────────────────────────────────────────────────────────
class Modality:
    """One behavior stream.

    * :meth:`compute_segment` (chronic behavior capsule): one segment's rows.
    * :meth:`finalize` (collector): a step on the whole concatenated table;
      none by default.
    * :meth:`plot` (collector): the figure; by default one envelope panel per
      numeric column (:func:`plot_envelope`).

    ``Modality(name)`` is the generic modality, used for parts of a modality
    with no registered class.
    """

    name = ""
    columns: tuple = ()
    #: Collector order (lowest first): a modality whose plot reads another's table goes after it
    order = 0
    #: Per-segment counters in ``pirouette:info`` that the collector sums over the segments
    summed_info: tuple = ()

    def __init__(self, name: str | None = None):
        if name is not None:
            self.name = name

    @property
    def all_columns(self):
        return TIME_COLUMNS + tuple(self.columns)

    def compute_segment(self, job: dict, epoch: Epoch, out_dir: Path) -> Path | None:
        raise NotImplementedError(f"no segment computation for {self.name!r}")

    def finalize(self, table: Table, epoch: Epoch, params: dict, out_dir: Path) -> Table:
        return table

    def plot(self, table: Table, epoch: Epoch, path: Path, params: dict) -> dict:
        return plot_envelope(table, epoch, path, title=f"{epoch.session_name}: {self.name}",
                             gap_s=float(params.get("gap_s", 1.0)))

    def finish_rows(self, df: pd.DataFrame, epoch: Epoch) -> pd.DataFrame:
        """Crop to the epoch, sort, and add the common time columns (on the spikes'
        clock, through :meth:`Epoch.to_clock`)."""
        df = df[epoch.in_epoch(df["harp_time_s"].to_numpy("float64"))]
        df = df.sort_values("harp_time_s", kind="stable").reset_index(drop=True)
        df["sort_time_s"] = epoch.sort_time(df["harp_time_s"])
        df["in_ephys"] = epoch.in_ephys(df["harp_time_s"])
        return df


#: Nominal BNO055 rate (Hz); the measured median interval is 9.984 ms, with jitter
BNO_NATIVE_HZ = 100.0
#: The BNO055 time source (acceleration parameter ``time``), see
#: :func:`pirouette_data.kinematics.read_bno_acceleration`
BNO_DEFAULT_TIME = "onix_clock"


def bno_time_source(params: dict) -> str:
    """The acceleration ``time`` parameter, checked: ``"onix_clock"`` (default:
    each sample's Value.Clock through the Harp sync rows' Value.HarpTime, the
    hardware Harp time the spikes are on) or ``"seconds"`` (the file's Seconds,
    the PC's stamp)."""
    from pirouette_data.kinematics import BNO_TIME_SOURCES

    value = params.get("time")
    if value is None or (isinstance(value, str) and not value.strip()):
        return BNO_DEFAULT_TIME
    value = str(value).strip().lower()
    if value not in BNO_TIME_SOURCES:
        raise ValueError(f"acceleration time must be one of {BNO_TIME_SOURCES}, got {value!r}")
    return value


def bno_timing_summary(sources, parts, time_source: str) -> dict:
    """How one segment's BNO055 samples were timed (table metadata, and logged).

    With ``onix_clock``: the samples timed by their ONIX clock, the files that
    had no usable Harp sync file (their samples keep Seconds) and how far the
    file's Seconds is from the clock-based time.
    """
    summary = {"source": time_source}
    if time_source != "onix_clock":
        summary["description"] = "Seconds: the Harp time the PC attached to each sample"
        return summary
    summary["description"] = ("Value.Clock (ONIX hardware clock) mapped through the hour's Harp sync "
                              "rows (Value.Clock latched at Value.HarpTime), as the ephys samples")
    without = [str(s) for s, p in zip(sources, parts) if len(p) and not p["timed_by_clock"].any()]
    timed = sum(int(p["timed_by_clock"].sum()) for p in parts)
    total = sum(len(p) for p in parts)
    summary.update(samples=total, samples_timed_by_clock=timed, files_without_harp_sync=without)
    diffs = [(p["logged_seconds"] - p["seconds"]).to_numpy()[p["timed_by_clock"].to_numpy()] for p in parts]
    d = np.concatenate(diffs) * 1e3 if diffs else np.zeros(0)
    if d.size:
        summary["seconds_minus_clock_time_ms"] = {
            "median": float(np.median(d)), "p1": float(np.percentile(d, 1)),
            "p99": float(np.percentile(d, 99)), "min": float(d.min()), "max": float(d.max()),
            "over_5_ms": int(np.sum(np.abs(d) > 5)), "over_0_5_s": int(np.sum(np.abs(d) > 500)),
        }
    if without:
        log.warning(f"\tacceleration: {len(without)} BNO file(s) without a usable Harp sync file keep "
                    f"Seconds: {[Path(s).name for s in without][:3]}")
    if d.size:
        s = summary["seconds_minus_clock_time_ms"]
        log.info(f"\tacceleration: {timed:,} of {total:,} samples timed by the ONIX clock; Seconds minus "
                 f"that: median {s['median']:+.2f} ms, 1-99 pct {s['p1']:+.2f} to {s['p99']:+.2f} ms, "
                 f"{s['over_5_ms']:,} over 5 ms")
    return summary


def acceleration_downsample_hz(params: dict) -> float | None:
    """The ``downsample_hz`` parameter, checked; ``None`` keeps every sample.

    The bins must tile every Harp hour (3600 * hz a whole number, e.g. 50, 25,
    10, 1, 0.5 Hz): hourly files lie within their hour and segments are whole
    hours, so no bin is split between two segments.
    """
    hz = params.get("downsample_hz")
    if hz is None or (isinstance(hz, str) and hz.strip().lower() in ("", "none", "null")):
        return None
    hz = float(hz)
    if not 0 < hz <= BNO_NATIVE_HZ:
        raise ValueError(f"acceleration downsample_hz must be in (0, {BNO_NATIVE_HZ:g}] or None, got {hz:g}")
    bins_per_hour = SECONDS_PER_HOUR * hz
    if abs(bins_per_hour - round(bins_per_hour)) > 1e-9:
        raise ValueError(f"acceleration downsample_hz {hz:g}: 3600 * hz must be a whole number "
                         "so the bins tile every Harp hour")
    return hz


def bin_mean(df: pd.DataFrame, hz: float, value_columns) -> pd.DataFrame:
    """Mean of each column in bins of 1/hz s on the absolute Harp grid.

    Bin k covers [k / hz, (k + 1) / hz); its row is stamped at the bin center.
    Bins with no samples get no row, so gaps stay gaps.
    """
    t = df["harp_time_s"].to_numpy("float64")
    k = np.floor(t * hz).astype(np.int64)
    keys, inverse = np.unique(k, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(keys))
    out = {"harp_time_s": (keys + 0.5) / hz}
    for c in value_columns:
        sums = np.bincount(inverse, weights=df[c].to_numpy("float64"), minlength=len(keys))
        out[c] = (sums / counts).astype(df[c].dtype)
    return pd.DataFrame(out)


class Acceleration(Modality):
    """Head-mounted BNO055 acceleration, about 100 Hz.

    Each sample is timed by its ONIX clock (``Value.Clock``) through the hour's
    Harp sync rows, the hardware mapping the ephys samples get (parameter
    ``time``: ``"onix_clock"``, the default, or ``"seconds"`` for the file's
    Seconds). Every sample by default. With ``downsample_hz`` (e.g. 10), the mean
    of each 1/hz s bin on the Harp clock (a boxcar, which also low-passes). The
    magnitude is the mean of the per-sample magnitudes, so movement does not
    cancel out.
    """

    name = "acceleration"
    subdir = "behavior/OnixBNO055Data"
    columns = (
        Column("acceleration_x_m_s2", "float32", "Acceleration X", "m/s^2", "BNO055 X axis"),
        Column("acceleration_y_m_s2", "float32", "Acceleration Y", "m/s^2", "BNO055 Y axis"),
        Column("acceleration_z_m_s2", "float32", "Acceleration Z", "m/s^2", "BNO055 Z axis"),
        Column("acceleration_magnitude_m_s2", "float32", "Acceleration magnitude", "m/s^2",
               "sqrt(x^2 + y^2 + z^2)"),
    )
    #: Plot panels, top to bottom
    plot_channels = ("acceleration_magnitude_m_s2", "acceleration_x_m_s2", "acceleration_y_m_s2",
                     "acceleration_z_m_s2")

    def compute_segment(self, job, epoch, out_dir):
        from pirouette_data.ingestion import get_s3_client
        from pirouette_data.kinematics import list_bno_chunks, read_bno_acceleration

        params = job["modalities"].get(self.name, {})
        time_source = bno_time_source(params)
        root = epoch.session_s3_path
        client = get_s3_client() if root.startswith("s3://") else None
        sources = [s for s, _ in list_bno_chunks(f"{root}/{self.subdir}", s3_client=client)]
        mine = files_in_window(sources, (job["files_from_harp_s"], job["files_to_harp_s"]))
        log.info(f"\tacceleration: {len(mine)} BNO file(s), timed by {time_source}")
        if not mine:
            return None
        with ThreadPoolExecutor(max_workers=int(params.get("workers", 8))) as pool:
            parts = list(pool.map(lambda s: read_bno_acceleration(s, s3_client=client, time=time_source),
                                  mine))
        timing = bno_timing_summary(mine, parts, time_source)
        acc = pd.concat(parts, ignore_index=True)
        x, y, z = (acc[c].to_numpy("float64") for c in ("x", "y", "z"))
        df = pd.DataFrame({
            "harp_time_s": acc["seconds"].to_numpy("float64"),
            "acceleration_x_m_s2": x.astype("float32"),
            "acceleration_y_m_s2": y.astype("float32"),
            "acceleration_z_m_s2": z.astype("float32"),
            "acceleration_magnitude_m_s2": np.sqrt(x * x + y * y + z * z).astype("float32"),
        })
        hz = acceleration_downsample_hz(params)
        if hz is not None:
            # Crop the samples to the epoch first, so edge bins hold only epoch samples
            df = df[epoch.in_epoch(df["harp_time_s"].to_numpy("float64"))]
            df = bin_mean(df, hz, [c.name for c in self.columns])
        df = self.finish_rows(df, epoch)
        if df.empty:
            return None
        path = out_dir / f"{part_name(epoch.session_name, self.name, job['segment_index'])}{PART_SUFFIX}"
        return write_part(df, path, self.all_columns, epoch, self.name,
                          {"files": [str(s) for s in mine], "downsample_hz": hz,
                           "sampling": "every sample" if hz is None else f"mean of 1/{hz:g} s bins, "
                                       "stamped at the bin center",
                           "timing": timing})

    def plot(self, table, epoch, path, params):
        hz = acceleration_downsample_hz(params)
        gap_s = float(params.get("gap_s", 1.0))
        if hz is not None:
            gap_s = max(gap_s, 1.5 / hz)  # consecutive bins are 1/hz apart
        what = "every sample" if hz is None else f"downsampled to {hz:g} Hz"
        return plot_envelope(table, epoch, path, channels=list(self.plot_channels),
                             title=f"{epoch.session_name}: BNO055 acceleration ({what})",
                             day_night_strip=True, gap_s=gap_s)


class Luminance(Modality):
    """Normalized luminance of a behavior camera (external lighting) and the
    adaptive light-state model fitted to it."""

    name = "luminance"
    columns = (
        Column("luminance_raw", "float64", "Raw luminance", "",
               "Mean pixel value / 255 of the sampled frame"),
        Column("video_file", "str", "Video file", "", "Video chunk the frame is from"),
        Column("video_frame", "int64", "Video frame", "", "Frame index in the video chunk"),
    )
    #: Added by finalize, over the whole epoch
    final_columns = (
        Column("luminance_2f", "float64", "Two-sample luminance", "",
               "Average of each sample and the one before it (raw units)"),
        Column("luminance_norm", "float64", "Normalized luminance", "",
               "luminance_2f scaled over the epoch (see pirouette:info scaling), 0-1"),
        Column("light_state", "float64", "Light state", "",
               "Adaptive light-cycle model: 0 = off, 1 = on, in between during a ramp"),
        Column("light_on", "int8", "Light on", "", "1 where light_state >= 0.5, else 0"),
    )

    def compute_segment(self, job, epoch, out_dir):
        from pirouette_data import ingestion, luminance

        p = {"camera": "TopCamera", "sample_hz": 0.25, "mode": "keyframe", "anonymous_s3": True,
             **job["modalities"].get(self.name, {})}
        video_uri = f"{epoch.session_s3_path}/behavior-videos"
        s3 = luminance.make_s3_client(p["anonymous_s3"], max_connections=8)
        keys = ingestion.list_camera_csv_keys(video_uri, p["camera"], s3_client=s3)
        mine = files_in_window(keys, (job["files_from_harp_s"], job["files_to_harp_s"]))
        log.info(f"\tluminance: {len(mine)} {p['camera']} chunk(s)")
        if not mine:
            return None
        tables = [
            table for _, table, _ in luminance.process_chunks(
                video_uri, p["camera"], mine, sample_hz=p["sample_hz"], mode=p["mode"],
                anonymous=p["anonymous_s3"], n_workers=p.get("workers"),
                max_decodes=p.get("max_decodes"), io_threads=int(p.get("io_threads", 8)),
            )
        ]
        raw = pd.concat(tables, ignore_index=True).drop_duplicates(["source_file", "frame"])
        df = pd.DataFrame({
            "harp_time_s": raw["harp_time"].to_numpy("float64"),
            "luminance_raw": raw["luminance"].to_numpy("float64"),
            "video_file": raw["source_file"].astype(str).to_numpy(),
            "video_frame": raw["frame"].to_numpy("int64"),
        })
        df = self.finish_rows(df, epoch)
        if df.empty:
            return None
        path = out_dir / f"{part_name(epoch.session_name, self.name, job['segment_index'])}{PART_SUFFIX}"
        info = {"camera": p["camera"], "sample_hz": p["sample_hz"], "mode": p["mode"]}
        return write_part(df, path, self.all_columns, epoch, self.name, info)

    def finalize(self, table, epoch, params, out_dir):
        """Over the whole epoch: the two-sample average, the scaling (default
        min-max) and the adaptive light-state model. Rewrites the table with those
        columns, and writes the light model's ramp plots, events and fit next to it."""
        from pirouette_data import luminance

        p = {"scaling": luminance.DEFAULT_SCALING, "low_percentile": luminance.DEFAULT_LOW_PERCENTILE,
             "high_percentile": luminance.DEFAULT_HIGH_PERCENTILE, "light_cycle": True, **params}
        df = table.read()
        df = (df.drop_duplicates(["video_file", "video_frame"])
                .sort_values("harp_time_s", kind="stable").reset_index(drop=True))
        df["luminance_2f"], df["luminance_norm"] = luminance.normalized_luminance(
            df["luminance_raw"].to_numpy(), p["low_percentile"], p["high_percentile"], p["scaling"])
        df["light_state"], df["light_on"] = np.nan, np.int8(0)
        stem = table.parquet_path.parent / table.parquet_path.stem
        notes = []
        fitted = bool(p["light_cycle"]) and self._fit_light_cycle(df, stem, notes)
        info = {**table.metadata().get("pirouette:info", {}), "scaling": p["scaling"],
                "light_cycle": fitted, "notes": notes}
        columns = TIME_COLUMNS + self.columns + self.final_columns
        return write_table(df, stem, columns, table_metadata(columns, epoch, self.name, info))

    def _fit_light_cycle(self, df, stem, notes) -> bool:
        from pirouette_data import ingestion
        from pirouette_data import light_cycle_adaptive as lca
        from pirouette_data.light_cycle import save_light_cycle

        times = pd.DatetimeIndex(ingestion.harp_to_datetime(df["harp_time_s"]))
        y = df["luminance_norm"].to_numpy("float64")
        ok = np.isfinite(y)
        try:
            ad = lca.fit_adaptive_ramps(times[ok], y[ok])
            if not ad.events["fitted"].any():
                raise ValueError("no lights-on or lights-off ramp has enough data")
        except Exception as exc:  # too little data, e.g. a short test epoch
            notes.append(f"light-cycle fit failed: {exc}")
            log.warning(f"\tluminance: light-cycle fit failed ({exc}); light_state left NaN")
            return False
        # fit_adaptive_ramps keeps rows in time order (the table already is)
        state = ad.table["light_state"].to_numpy()
        df.loc[ok, "light_state"] = state
        df.loc[ok, "light_on"] = (state >= 0.5).astype(np.int8)
        extras = {
            "ramps_on": lambda p: lca.plot_ramps(ad, "on", p),
            "ramps_off": lambda p: lca.plot_ramps(ad, "off", p),
            "ramp_summary": lambda p: lca.plot_ramp_summary(ad, p),
        }
        for suffix, make in extras.items():
            try:
                make(stem.parent / f"{stem.name}_{suffix}.png")
            except Exception as exc:  # e.g. no ramp of one kind fitted
                notes.append(f"{suffix} plot skipped: {exc}")
        ad.events.to_csv(stem.parent / f"{stem.name}_ramp_events.csv", index=False)
        save_light_cycle(ad.base, stem.parent / f"{stem.name}_light_cycle.json")
        log.info("\t" + lca.describe(ad).replace("\n", "\n\t"))
        return True

    def plot(self, table, epoch, path, params):
        """Normalized luminance (top) and the light state (bottom, if fitted): a
        line through every sample, broken and shaded salmon where samples are more
        than 10x the median spacing apart (and before the first / after the last
        sample); the ephys gaps and filler grey."""
        import matplotlib.pyplot as plt

        df = table.read(["sort_time_s", "luminance_norm", "light_state"])
        t = df["sort_time_s"].to_numpy()
        gap_s = 10 * float(np.median(np.diff(t))) if len(t) > 1 else np.inf
        gaps, _ = _sample_gaps(t, gap_s, None)
        brk = np.searchsorted(t, [b for _, b in gaps])
        gaps += _edge_gaps(float(t[0]), float(t[-1]), epoch.duration_s, gap_s)

        def line(v):
            return np.insert(t.astype(float), brk, np.nan), np.insert(np.asarray(v, float), brk, np.nan)

        has_state = bool(np.isfinite(df["light_state"]).any())
        panels = [("luminance_norm", "Normalized luminance")]
        if has_state:
            panels.append(("light_state", "Light state (1 = on, 0 = off)"))
        fig, axes = plt.subplots(len(panels), 1, figsize=(14, 3.6 * len(panels)), sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax, (col, ylabel) in zip(axes, panels):
            _shade(ax, gaps, "salmon", label="No luminance samples")
            _shade(ax, epoch.invalid_sort_time(), "0.75", alpha=0.6, label="Ephys gap / filler")
            ax.plot(*line(df[col]), color="black", lw=0.5)
            ax.set_ylabel(ylabel)
            ax.set_ylim(-0.05, 1.05)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_title(f"{epoch.session_name}: luminance" + (" and light state" if has_state else ""))
        if gaps or epoch.invalid_intervals_s:
            axes[0].legend(loc="upper right", frameon=False, fontsize=8)
        axes[-1].set_xlim(0, epoch.duration_s)
        _format_seconds_axis(axes[-1])
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return {"gaps": len(gaps), "gap_total_s": float(sum(b - a for a, b in gaps))}


class Poke(Modality):
    """Nose pokes and odor delivery from the Delphi controller (see :mod:`pirouette_data.pokes`).

    Each segment reads the controller's register files of its hours (plus an hour
    on each side, so a poke at an hour boundary gets its beam release and valve
    events) and writes one row per event: ``event`` "poke" (a registered poke),
    "initial" (segment 0: the odor delivered last before the epoch, stamped just
    after its start) or "recording" (a run of controller heartbeats, from
    ``harp_time_s`` to ``end_harp_s``, clipped to the segment). The collector's
    :meth:`finalize` splits them into the poke table, the odor changes (the
    first delivery of each new odor: when the mouse first got it), the controller
    outages (the epoch not covered by heartbeat runs) and the poke rate over the
    whole epoch (blank during outages).

    Parameters (``job["modalities"]["poke"]``): ``fluidics_version`` (v1, v2),
    ``experiment_type`` (seinfeld: skipped; bonhoeffer; oddball), ``odor_mapping``
    (``"<valve>_<odor name>, ..."``), ``tau_s`` (rate decay time constant),
    ``rate_step_s`` (rate grid spacing), ``outage_gap_s`` (heartbeat gap counted
    as an outage), ``workers``.
    """

    name = "poke"
    subdir = "behavior/DelphiController"
    #: Collected after luminance: the plot shows its light state
    order = 1
    summed_info = ("pokes_dropped_no_beam_break",)
    columns = (
        Column("event", "str", "Event", "",
               "'poke' (registered poke), 'initial' (odor delivered last before the epoch) "
               "or 'recording' (heartbeat run)"),
        Column("end_harp_s", "float64", "End", "s", "Recording rows: end of the heartbeat run (Harp time)"),
        Column("poke_duration_s", "float64", "Poke duration", "s",
               "Beam break duration around the registered poke (RawPokeState 1 -> 0)"),
        Column("final_valve_open_s", "float64", "Final valve open", "s",
               "How long the final valve was open for this poke: the odor delivery time "
               "(NaN when no odor was delivered)"),
        Column("odor_valve", "int64", "Odor valve", "",
               "ValveState bit of the odor valve delivered (0-based; -1: none). Odor change: the new odor"),
        Column("odor_name", "str", "Odor", "", "Odor name from the odor mapping ('valve<N>' if unmapped)"),
    )
    poke_columns = columns[2:]
    rate_columns = (
        Column("poke_rate_per_min", "float64", "Poke rate", "pokes/min",
               "Causal exponential-kernel poke rate: each poke adds 1/tau, decaying with time "
               "constant tau (pirouette:info tau_s); NaN while the controller was not logging"),
        Column("odor_valve", "int64", "Odor valve", "",
               "Odor delivered last at this time: the odor since its first delivery (-1: none yet)"),
        Column("odor_name", "str", "Odor", "", "Odor delivered last at this time"),
    )
    change_columns = columns[4:]
    outage_columns = (
        Column("end_harp_s", "float64", "Outage end", "s", "End of the outage (Harp time; start: harp_time_s)"),
        Column("end_sort_time_s", "float64", "Outage end", "s", "End of the outage (sort time)"),
        Column("duration_s", "float64", "Outage duration", "s",
               "Time without a controller heartbeat (Harp core register 8, 1 Hz)"),
    )

    def compute_segment(self, job, epoch, out_dir):
        from pirouette_data import pokes
        from pirouette_data.ingestion import get_s3_client

        p = pokes.poke_params(job["modalities"].get(self.name, {}))
        if p["experiment_type"] in pokes.SKIP_EXPERIMENTS:
            log.info(f"\tpoke: experiment type {p['experiment_type']}: no poke analyses")
            return None
        layout, mapping = pokes.FLUIDICS[p["fluidics_version"]], p["odor_mapping"]
        root = epoch.session_s3_path
        client = get_s3_client() if root.startswith("s3://") else None
        device_dir = f"{root}/{self.subdir}"
        files = pokes.list_register_files(device_dir, s3_client=client)
        if not files:
            log.warning(f"\tWARNING poke: no {pokes.DEVICE} register files in {device_dir}: "
                        "poke analyses skipped")
            return None
        lo, hi = job["files_from_harp_s"], job["files_to_harp_s"]
        context = (lo - SECONDS_PER_HOUR, hi + SECONDS_PER_HOUR)
        first = job["segment_index"] == 0
        regs = {}
        for name in pokes.REGISTERS:
            # Segment 0 reads every earlier poke and valve file: the odor delivered last
            # before the epoch.
            # The heartbeat is only needed in the segment's own hours.
            window = ((lo, hi) if name == "Heartbeat" else (-np.inf, context[1]) if first else context)
            mine = files_in_window(files.get(name, []), window)
            regs[name] = pokes.read_register(mine, name, s3_client=client, workers=int(p.get("workers", 8)))
        log.info(f"\tpoke: {', '.join(f'{n} {len(df):,}' for n, df in regs.items())} events "
                 f"(fluidics {layout.name})")

        all_pokes = pokes.extract_pokes(regs["ValveState"], regs["PokeState"], regs["RawPokeState"], layout, mapping)
        dropped_t = np.asarray(all_pokes.attrs.get("dropped_t", []))
        dropped = int(((dropped_t >= lo) & (dropped_t < hi)).sum())
        if dropped:
            log.info(f"\tpoke: {dropped} PokeState = 1 event(s) outside any beam break dropped")
        ev = all_pokes[(all_pokes["harp_time_s"] >= lo) & (all_pokes["harp_time_s"] < hi)].assign(event="poke")
        extra = []
        if first:
            # The odor delivered last before the epoch, stamped just after its start
            start = epoch.harp_bounds[0]
            delivered = all_pokes[(all_pokes["harp_time_s"] < start) & (all_pokes["odor_valve"] >= 0)]
            if len(delivered):
                last = delivered.iloc[-1]
                extra.append(pd.DataFrame({"harp_time_s": [start + 1e-3], "event": ["initial"],
                                           "odor_valve": [int(last["odor_valve"])],
                                           "odor_name": [last["odor_name"]]}))
        df = pd.concat([ev, *extra], ignore_index=True)
        for col in ("end_harp_s", "poke_duration_s", "final_valve_open_s"):
            df[col] = df[col] if col in df else np.nan
        df = self.finish_rows(df, epoch)

        # Heartbeat runs, clipped to the segment and the epoch (timed at their start)
        h_start, h_end = epoch.harp_bounds
        runs = pokes.recording_runs(regs["Heartbeat"]["t"], p["outage_gap_s"])
        runs = np.clip(runs, max(lo, h_start), min(hi, h_end))
        runs = runs[runs[:, 1] > runs[:, 0]]
        if len(runs):
            rec = pd.DataFrame({"harp_time_s": runs[:, 0], "end_harp_s": runs[:, 1], "event": "recording",
                                "poke_duration_s": np.nan, "final_valve_open_s": np.nan,
                                "odor_valve": pokes.NO_ODOR, "odor_name": ""})
            rec["sort_time_s"] = epoch.sort_time(rec["harp_time_s"])
            rec["in_ephys"] = epoch.in_ephys(rec["harp_time_s"])
            df = pd.concat([df, rec], ignore_index=True).sort_values("harp_time_s", kind="stable")
            df = df.reset_index(drop=True)
        if df.empty:
            return None
        n_pokes = int((df["event"] == "poke").sum())
        delivered = int(((df["event"] == "poke") & (df["odor_valve"] >= 0)).sum())
        if n_pokes and not delivered:
            log.warning(f"\tWARNING poke: none of {n_pokes} pokes opened the final valve (bit "
                        f"{layout.final_valve}) with an odor valve: is fluidics {layout.name} right?")
        path = out_dir / f"{part_name(epoch.session_name, self.name, job['segment_index'])}{PART_SUFFIX}"
        info = {"fluidics_version": layout.name, "experiment_type": p["experiment_type"],
                "odor_mapping": {str(k): v for k, v in mapping.items()},
                "pokes": n_pokes, "pokes_with_odor": delivered, "pokes_dropped_no_beam_break": dropped,
                "files": [s for name in pokes.REGISTERS for s in files_in_window(files.get(name, []), (lo, hi))]}
        return write_part(df, path, self.all_columns, epoch, self.name, info)

    def _stems(self, table: Table) -> dict[str, Path]:
        stem = table.parquet_path.parent / table.parquet_path.stem
        return {"pokes": stem, "rate": stem.parent / f"{stem.name}_rate",
                "changes": stem.parent / f"{stem.name}_odor_changes",
                "outages": stem.parent / f"{stem.name}_controller_outages"}

    def finalize(self, table, epoch, params, out_dir):
        """Split the events into the poke table (rewritten at the table's stem), the
        odor changes (``_odor_changes``), the controller outages
        (``_controller_outages``: the epoch not covered by heartbeat runs) and the
        poke rate on a regular grid over the epoch with the odor delivered last at each
        time (``_rate``; NaN during outages)."""
        from pirouette_data import pokes

        p = pokes.poke_params(params)
        df = table.read()
        event = df["event"]
        poke_df = df[event == "poke"].sort_values("harp_time_s", kind="stable").reset_index(drop=True)
        # Odor changes: the first delivery of each new odor (the first row: the odor
        # delivered last before the epoch, at its start)
        initial = df[event == "initial"]
        init_valve = int(initial["odor_valve"].iloc[0]) if len(initial) else pokes.NO_ODOR
        changes = pokes.delivered_odor_changes(poke_df, init_valve)
        if len(initial):
            changes = pd.concat([initial[["harp_time_s", "odor_valve", "odor_name"]], changes], ignore_index=True)
        changes = self.finish_rows(changes, epoch)
        rec = df[event == "recording"]

        start, end = epoch.harp_bounds
        notes = []
        if len(rec):
            runs = rec[["harp_time_s", "end_harp_s"]].to_numpy("float64")
            gaps = pokes.outages(runs, start, end, p["outage_gap_s"])
        else:  # no heartbeat register in the data: outages unknown, none drawn
            gaps = np.zeros((0, 2))
            notes.append(f"no {pokes.DEVICE} heartbeat (register 8): controller outages unknown")
        outage = pd.DataFrame({"harp_time_s": gaps[:, 0], "end_harp_s": gaps[:, 1],
                               "duration_s": gaps[:, 1] - gaps[:, 0]})
        outage["sort_time_s"] = epoch.sort_time(outage["harp_time_s"])
        outage["end_sort_time_s"] = epoch.sort_time(outage["end_harp_s"])
        outage["in_ephys"] = epoch.in_ephys(outage["harp_time_s"])

        step = p["rate_step_s"]
        grid = np.arange(math.ceil(start / step) * step, end, step)
        rate = pd.DataFrame({"harp_time_s": grid})
        rate["poke_rate_per_min"] = 60.0 * pokes.exponential_rate(poke_df["harp_time_s"], grid, p["tau_s"])
        rate.loc[pokes.in_intervals(grid, gaps), "poke_rate_per_min"] = np.nan
        rate["odor_valve"], rate["odor_name"] = pokes.odor_at(grid, changes)
        rate = self.finish_rows(rate, epoch)

        info = {**table.metadata().get("pirouette:info", {}), "tau_s": p["tau_s"], "rate_step_s": step,
                "outage_gap_s": p["outage_gap_s"],
                "fluidics_version": p["fluidics_version"], "experiment_type": p["experiment_type"],
                "odor_mapping": {str(k): v for k, v in p["odor_mapping"].items()},
                "pokes": len(poke_df), "pokes_with_odor": int((poke_df["odor_valve"] >= 0).sum()),
                "odor_changes": len(changes),
                "heartbeat": bool(len(rec)),
                "controller_outages": len(outage), "controller_outage_s": float(outage["duration_s"].sum()),
                "notes": notes}
        if len(poke_df) and not info["pokes_with_odor"]:
            notes.append(f"no poke delivered an odor with fluidics {p['fluidics_version']}: check it")
        stems = self._stems(table)
        for key, frame, cols in (("changes", changes, self.change_columns), ("rate", rate, self.rate_columns),
                                 ("outages", outage, self.outage_columns)):
            columns = TIME_COLUMNS + cols
            write_table(frame, stems[key], columns, table_metadata(columns, epoch, self.name, info))
        columns = TIME_COLUMNS + self.poke_columns
        log.info(f"\tpoke: {len(poke_df):,} pokes ({info['pokes_with_odor']:,} with odor), "
                 f"{len(changes)} odor change(s), {len(outage)} controller outage(s) "
                 f"({info['controller_outage_s'] / 3600:.2f} h), rate every {step:g} s with tau {p['tau_s']:g} s")
        return write_table(poke_df, stems["pokes"], columns, table_metadata(columns, epoch, self.name, info))

    def plot(self, table, epoch, path, params):
        """Every experiment: light state, poke rate and raster over the epoch (the
        main figure). Bonhoeffer also: ``_24h.png``, one row per day."""
        from pirouette_data import pokes

        p = pokes.poke_params(params)
        stems = self._stems(table)
        poke_df = table.read()
        rate = pd.read_parquet(stems["rate"].with_suffix(".parquet"))
        changes = pd.read_parquet(stems["changes"].with_suffix(".parquet"))
        outage = pd.read_parquet(stems["outages"].with_suffix(".parquet"))
        known = bool(table.metadata().get("pirouette:info", {}).get("heartbeat", True))
        light_path = path.parent.parent / "luminance" / f"{epoch.session_name}_luminance.parquet"
        light = None
        if light_path.exists():
            light = pd.read_parquet(light_path, columns=["sort_time_s", "light_state"])
        else:
            log.info(f"\tpoke: no {light_path.name}: overview without the light state")
        names = {**dict(zip(changes["odor_valve"], changes["odor_name"])),
                 **dict(zip(poke_df["odor_valve"], poke_df["odor_name"]))}
        colors = pokes.odor_colors(names)
        title = f"{epoch.session_name}: pokes ({p['experiment_type']}, fluidics {p['fluidics_version']})"
        pokes.plot_overview(poke_df, rate, changes, epoch, path, light, colors, p["tau_s"], title,
                            outage_sort_s=list(zip(outage["sort_time_s"], outage["end_sort_time_s"])),
                            outages_known=known)
        plots = [path.name]
        if p["experiment_type"] == "bonhoeffer":
            day_path = path.with_name(f"{path.stem}_24h.png")
            pokes.plot_24h(poke_df, rate, epoch, day_path, colors, p["tau_s"], title, changes=changes)
            plots.append(day_path.name)
        return {"plots": plots, "light_state": light is not None}


MODALITIES: dict[str, Modality] = {m.name: m for m in (Acceleration(), Luminance(), Poke())}


def modality(name: str) -> Modality:
    """The registered modality, or the generic one for an unknown modality name."""
    return MODALITIES.get(name) or Modality(name)


# ── Dispatch and chronic behavior capsule entry points ───────────────────────
def dispatch(data_dir: Path, results_dir: Path, segment_hours: int, modalities: dict) -> list[Path]:
    """Behavior job json per segment, from the chronic dispatch's ``job_*.json``
    and the timestamp alignment's ``timestamps_<recording>.json``.

    All shanks of a session share one epoch (the alignment computes the same
    mapping for them); a session whose shanks disagree raises.
    """
    unknown = sorted(set(modalities) - set(MODALITIES))
    if unknown:
        raise ValueError(f"Unknown modalities {unknown}; known: {sorted(MODALITIES)}")
    if "acceleration" in modalities:
        # Fail here, not in every instance
        acceleration_downsample_hz(modalities["acceleration"])
        bno_time_source(modalities["acceleration"])
    if "poke" in modalities:
        from pirouette_data import pokes

        p = pokes.poke_params(modalities["poke"])
        if p["experiment_type"] in pokes.SKIP_EXPERIMENTS:
            log.info(f"poke: experiment type {p['experiment_type']} has no poke analyses: poke dropped")
            modalities = {k: v for k, v in modalities.items() if k != "poke"}
        else:
            # The checked values go to every segment (the odor mapping as {valve: name})
            modalities = {**modalities, "poke": {**modalities["poke"], **p, "odor_mapping": {
                str(k): v for k, v in p["odor_mapping"].items()}}}
    jobs = {}
    for p in find_files(data_dir, "job*.json"):
        try:
            job = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(job, dict) and "recording_dict" in job and "session_s3_path" in job:
            jobs[job["recording_name"]] = job
    epochs: dict[str, Epoch] = {}
    for p in find_files(data_dir, "timestamps_*.json"):
        ts = json.loads(p.read_text())
        job = jobs.get(ts.get("recording_name"))
        if job is None:
            log.warning(f"{p.name}: no job json for {ts.get('recording_name')}; skipped")
            continue
        epoch = epoch_from_alignment(ts, job["session_name"], job["session_s3_path"], p.name)
        if epoch.behavior_clock is None and not spikes_on_harp_time(ts):
            log.warning(
                f"{p.name}: behavior stays on Harp time ({ts.get('behavior_time_base_note') or 'no behavior_clock'}"
                "), but the spikes' clock is not Harp time (time base "
                f"{ts.get('time_base', ts.get('timestamp_source', {}).get('kind', 'times_seg0'))}): they can "
                "differ by tens of ms, more in some hours. Rerun the timestamp alignment with time base harp"
            )
        known = epochs.get(epoch.session_name)
        if known is None:
            epochs[epoch.session_name] = epoch
        elif (abs(known.clock_start_s - epoch.clock_start_s) > 1e-6
              or abs(known.clock_end_s - epoch.clock_end_s) > 1e-6
              or known.behavior_time_base != epoch.behavior_time_base
              or known.behavior_clock != epoch.behavior_clock):
            raise RuntimeError(f"{p.name}: its epoch differs from {known.source} in the same session")
        else:
            known.recording_names += epoch.recording_names
    results_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for epoch in epochs.values():
        windows = segment_windows(epoch, segment_hours)
        log.info(f"{epoch.session_name}: {harp_iso(epoch.clock_start_s)} to {harp_iso(epoch.clock_end_s)} "
                 f"({epoch.duration_s / 3600:.2f} h clock, {len(epoch.invalid_intervals_s)} ephys gap/filler "
                 f"interval(s)) -> {len(windows)} segment(s) of {segment_hours} h")
        if epoch.behavior_clock is not None:
            offset = np.subtract(epoch.behavior_clock["clock_s"], epoch.behavior_clock["harp_s"])
            log.info(f"\tBehavior converted to the spikes' clock: spikes' clock minus Harp time median "
                     f"{np.median(offset) * 1e3:+.1f} ms, range {offset.min() * 1e3:+.1f} to "
                     f"{offset.max() * 1e3:+.1f} ms")
        elif epoch.behavior_time_base == "spikes":
            log.info("\tBehavior Harp time used as is (the spikes' clock is Harp time)")
        else:
            log.info("\tBehavior Harp time used as is: NOT the spikes' clock (see the warning above)")
        for i, (a, b) in enumerate(windows):
            job = {"format_version": FORMAT_VERSION, "session_name": epoch.session_name,
                   "segment_index": i, "num_segments": len(windows), "segment_hours": segment_hours,
                   "files_from_harp_s": a, "files_to_harp_s": b,
                   "files_from_iso": harp_iso(a), "files_to_iso": harp_iso(b),
                   "modalities": modalities, "epoch": epoch.to_dict()}
            path = results_dir / f"{JOB_PREFIX}{epoch.session_name}_segment{i:04d}.json"
            path.write_text(json.dumps(job, indent=2))
            written.append(path)
    return written


def run_segment(data_dir: Path, results_dir: Path) -> dict:
    """Compute every modality of the behavior job(s) found in data_dir.

    Everything is written flat in results_dir (no per-modality folders): each
    part ``<session>_<modality>_segment<NNNN>.parquet`` (or ``..._EMPTY.txt``) and
    a copy of the job. The names are unique per segment, so the collect
    connection merges all instances into one folder; the collector sorts the
    parts into modality folders.
    """
    import pyarrow.parquet as pq

    summary = {}
    results_dir.mkdir(parents=True, exist_ok=True)
    for job_path in find_files(data_dir, f"{JOB_PREFIX}*.json"):
        job = json.loads(job_path.read_text())
        epoch = Epoch.from_dict(job["epoch"])
        log.info(f"{job_path.name}: files from {job['files_from_iso']} to {job['files_to_iso']}")
        # The collector reads every segment's job (parameters, epoch) from here
        (results_dir / job_path.name).write_text(job_path.read_text())
        for name in job["modalities"]:
            out_dir = results_dir
            path = MODALITIES[name].compute_segment(job, epoch, out_dir)
            if path is None:
                marker = out_dir / f"{part_name(epoch.session_name, name, job['segment_index'])}{EMPTY_SUFFIX}"
                marker.write_text(f"No {name} samples in segment {job['segment_index']}\n")
                summary[(job_path.name, name)] = 0
            else:
                summary[(job_path.name, name)] = pq.ParquetFile(path).metadata.num_rows
                log.info(f"\t{name}: {summary[(job_path.name, name)]:,} rows -> {path.name}")
    return summary
