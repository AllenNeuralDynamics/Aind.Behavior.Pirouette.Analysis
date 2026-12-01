"""pirouette_data.chronic_behavior: epoch, segments, table format, collector steps."""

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


def test_segment_windows_whole_hours():
    ep = _epoch()
    windows = cb.segment_windows(ep, 1)
    first_hour = np.floor(T0 / 3600) * 3600
    assert windows[0][0] == first_hour
    assert windows[-1][1] == ep.clock_end_s
    assert all(b == c for (_, b), (c, _) in zip(windows[:-1], windows[1:]))
    with pytest.raises(ValueError):
        cb.segment_windows(ep, 1.5)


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


def _write_speed_segments(data, ep):
    """Two segment parts of an unregistered modality "speed", written out of order,
    flat in data (as the chronic behavior capsule writes them)."""
    cols = cb.TIME_COLUMNS + (cb.Column("speed_m_s", "float32", "Speed", "m/s", "test"),)
    folder = data
    parts = []
    for i, (a, b) in [(1, (3605.0, 3609.0)), (0, (0.0, 4.0))]:
        h = T0 + np.linspace(a, b, 40)
        df = pd.DataFrame({"harp_time_s": h, "sort_time_s": ep.sort_time(h), "in_ephys": ep.in_ephys(h),
                           "speed_m_s": np.arange(40, dtype="float32") + i})
        cb.write_part(df, folder / f"{cb.part_name('s', 'speed', i)}{cb.PART_SUFFIX}", cols, ep, "speed")
        parts.append((i, df))
    (folder / f"{cb.part_name('s', 'speed', 2)}{cb.EMPTY_SUFFIX}").write_text("empty\n")
    job = {"session_name": "s", "num_segments": 3, "modalities": {}, "epoch": ep.to_dict()}
    for i in range(3):
        (data / f"{cb.JOB_PREFIX}s_segment{i:04d}.json").write_text(json.dumps({**job, "segment_index": i}))
    expected = pd.concat([df for _, df in sorted(parts, key=lambda p: p[0])], ignore_index=True)
    return cols, expected


def test_collector_steps_generic_modality(tmp_path):
    """Segment parts -> concatenated parquet + npy (segment order) -> generic plot."""
    ep = _epoch()
    data = tmp_path / "data"
    cols, expected = _write_speed_segments(data, ep)

    jobs = cb.load_segment_jobs(data)
    assert list(jobs) == ["s"] and [j["segment_index"] for j in jobs["s"]] == [0, 1, 2]
    by_modality = cb.segment_parts(data, "s")
    assert list(by_modality) == ["speed"]
    parts, empty = by_modality["speed"]
    assert [cb.segment_index_of(p.name) for p in parts] == [0, 1] and len(empty) == 1

    out = tmp_path / "results" / "s" / "speed"
    table = cb.concatenate_segments(parts, out / "s_speed", ep)
    modality = cb.modality("speed")
    assert type(modality) is cb.Modality
    table = modality.finalize(table, ep, {}, out)
    info = modality.plot(table, ep, out / "s_speed.png", {})

    assert table.rows == 80
    df = pd.read_parquet(out / "s_speed.parquet")
    arr = np.load(out / "s_speed.npy")
    assert list(df.columns) == [c.name for c in cols] == list(arr.dtype.names)
    for c in df.columns:
        assert np.array_equal(df[c].to_numpy(), expected[c].to_numpy())
        assert np.array_equal(arr[c], expected[c].to_numpy())
    meta = pq.read_schema(out / "s_speed.parquet").metadata
    assert json.loads(meta[b"pirouette:columns"])["speed_m_s"]["unit"] == "m/s"
    assert (out / "s_speed.png").is_file()
    assert info["gaps"] >= 1  # the hour between the two segments, and the epoch ends


class _FakeModality(cb.Modality):
    """A modality with two segments: rows in segment 0, none in segment 1."""

    name = "fake_metric"
    columns = (cb.Column("value", "float32", "Value", "", "test"),)

    def compute_segment(self, job, epoch, out_dir):
        if job["segment_index"] == 1:
            return None
        h = epoch.clock_start_s + np.arange(5, dtype="float64")
        df = self.finish_rows(pd.DataFrame({"harp_time_s": h, "value": np.ones(5, "float32")}), epoch)
        path = out_dir / f"{cb.part_name(epoch.session_name, self.name, job['segment_index'])}{cb.PART_SUFFIX}"
        return cb.write_part(df, path, self.all_columns, epoch, self.name)


def test_run_segment_writes_flat_and_collector_finds_it(tmp_path, monkeypatch):
    """Parts and empty markers go straight into results (no modality folders);
    segment_parts finds them by name, including a modality name with underscores."""
    monkeypatch.setitem(cb.MODALITIES, "fake_metric", _FakeModality())
    ep = _epoch()
    results = tmp_path / "core_results"
    for i in range(2):
        data = tmp_path / f"core_data_{i}"
        data.mkdir()
        job = {"session_name": "s", "segment_index": i, "num_segments": 2, "modalities": {"fake_metric": {}},
               "files_from_iso": "", "files_to_iso": "", "epoch": ep.to_dict()}
        (data / f"{cb.JOB_PREFIX}s_segment{i:04d}.json").write_text(json.dumps(job))
        cb.run_segment(data, results)
    assert sorted(p.name for p in results.iterdir()) == [
        "behavior_job_s_segment0000.json", "behavior_job_s_segment0001.json",
        "s_fake_metric_segment0000.parquet", "s_fake_metric_segment0001_EMPTY.txt",
    ]
    assert not any(p.is_dir() for p in results.iterdir())
    parts, empty = cb.segment_parts(results, "s")["fake_metric"]
    assert [p.name for p in parts] == ["s_fake_metric_segment0000.parquet"]
    assert [p.name for p in empty] == ["s_fake_metric_segment0001_EMPTY.txt"]
