"""pirouette_data.chronic_behavior: epoch, shards, table format, generic collection."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from pirouette_data import chronic_behavior as cb

T0 = 3_863_878_502.646867  # a Harp time mid-hour


def _alignment(fs=1000.0):
    """timestamps_<recording>.json with one gap (frame 5000) and one filler region."""
    frames = [0, 4999, 5000, 9999]
    clock = [T0, T0 + 4.999, T0 + 4.999 + 3600.0, T0 + 9.999 + 3600.0]
    return {
        "recording_name": "rec_group0", "has_timestamps": True, "sampling_frequency": fs,
        "clock_start_s": clock[0], "clock_end_s": clock[-1],
        "mapping": {"pipeline_frame": frames, "clock_s": clock},
        "gaps": [{"pipeline_frame": 5000, "gap_s": 3599.999}],
        "filler_regions": [{"pipeline_start": 7000, "pipeline_end": 8000}],
    }


def _epoch():
    return cb.epoch_from_alignment(_alignment(), "s", "s3://bucket/s", "ts.json")


def test_epoch_from_alignment():
    ep = _epoch()
    assert ep.clock_start_s == T0
    assert ep.clock_end_s == pytest.approx(T0 + 9.999 + 3600.0 + 0.001)
    gap, filler = ep.invalid_intervals_s
    assert gap == pytest.approx([T0 + 5.0, T0 + 4.999 + 3600.0])
    assert filler[0] == pytest.approx(T0 + 3600.0 + 6.999)
    assert filler[1] == pytest.approx(T0 + 3600.0 + 8.0)


def test_epoch_needs_timestamps():
    with pytest.raises(ValueError):
        cb.epoch_from_alignment({"has_timestamps": False}, "s", "s3://b/s")


def test_in_ephys_and_sort_time():
    ep = _epoch()
    # before, first sample, before the gap, in the gap, in the filler, after it, end (exclusive)
    t = np.array([T0 - 1, T0, T0 + 4.9, T0 + 100.0, T0 + 3607.5, T0 + 3609.5, ep.clock_end_s])
    assert ep.in_ephys(t).tolist() == [False, True, True, False, False, True, False]
    assert ep.sort_time(t)[1] == 0.0


def test_shard_windows_whole_hours():
    ep = _epoch()
    windows = cb.shard_windows(ep, 1)
    first_hour = np.floor(T0 / 3600) * 3600
    assert windows[0][0] == first_hour
    assert windows[-1][1] == ep.clock_end_s
    assert all(b == c for (_, b), (c, _) in zip(windows[:-1], windows[1:]))
    with pytest.raises(ValueError):
        cb.shard_windows(ep, 1.5)


def test_files_in_window():
    names = [f"x/OnixBNO055Data_2026-06-09T{h:02d}-00-00.csv" for h in (18, 19, 20, 21)]
    hour19 = cb.file_hour_harp_s(names[1])
    assert cb.files_in_window(names, (hour19, hour19 + 7200)) == names[1:3]
    assert cb.file_hour_harp_s("no_hour.csv") is None


def test_envelope_matches_groupby():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 100, 5000))
    v = rng.normal(size=t.size)
    env = cb.Envelope(0, 100, 50, ["v"])
    env.add(t[:2000], {"v": v[:2000]})
    env.add(t[2000:], {"v": v[2000:]})
    px = np.clip((t / 100 * 50).astype(int), 0, 49)
    g = pd.Series(v).groupby(px)
    lo, hi = env.band("v")
    assert np.allclose(lo[g.min().index], g.min().to_numpy())
    assert np.allclose(hi[g.max().index], g.max().to_numpy())


def test_generic_collect_roundtrip(tmp_path):
    """Two parts of an unregistered modality -> one parquet + npy, same rows."""
    ep = _epoch()
    cols = cb.TIME_COLUMNS + (cb.Column("speed_m_s", "float32", "Speed", "m/s", "test"),)
    data = tmp_path / "data"
    folder = data / "speed"
    parts = []
    for i, (a, b) in enumerate([(0.0, 4.0), (3605.0, 3609.0)]):
        h = T0 + np.linspace(a, b, 40)
        df = pd.DataFrame({"harp_time_s": h, "sort_time_s": ep.sort_time(h), "in_ephys": ep.in_ephys(h),
                           "speed_m_s": np.arange(40, dtype="float32") + i})
        cb.write_part(df, folder / f"s_speed_shard{i:04d}.parquet", cols, ep, "speed")
        parts.append(df)
    job = {"session_name": "s", "num_shards": 2, "modalities": {}, "epoch": ep.to_dict()}
    for i in range(2):
        (data / f"{cb.JOB_PREFIX}s_shard{i:04d}.json").write_text(json.dumps({**job, "shard_index": i}))

    out = tmp_path / "results"
    summary = cb.collect(data, out)
    assert summary[("s", "speed")]["rows"] == 80
    table = pd.read_parquet(out / "s" / "speed" / "s_speed.parquet")
    arr = np.load(out / "s" / "speed" / "s_speed.npy")
    expected = pd.concat(parts, ignore_index=True)
    assert list(table.columns) == [c.name for c in cols] == list(arr.dtype.names)
    for c in table.columns:
        assert np.array_equal(table[c].to_numpy(), expected[c].to_numpy())
        assert np.array_equal(arr[c], expected[c].to_numpy())
    meta = pq.read_schema(out / "s" / "speed" / "s_speed.parquet").metadata
    assert json.loads(meta[b"pirouette:columns"])["speed_m_s"]["unit"] == "m/s"
    assert (out / "s" / "speed" / "s_speed.png").is_file()
    assert json.loads((out / "s" / "epoch.json").read_text())["clock_start_s"] == T0
