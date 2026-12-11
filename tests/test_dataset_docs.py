"""pirouette_data.dataset_docs: README.md and metadata.json of the collector's folders."""

import json

import numpy as np
import pandas as pd
import pytest
from test_chronic_behavior import T0, _epoch, _write_speed_segments

from pirouette_data import chronic_behavior as cb
from pirouette_data import dataset_docs as docs


def _collect(parts, out, ep, name, params, sum_info=()):
    """The collector's steps 2-4 on one modality, as run_capsule runs them."""
    modality = cb.modality(name)
    table = cb.concatenate_segments(parts, out / f"s_{name}", ep, sum_info=sum_info)
    table = modality.finalize(table, ep, params, out)
    return modality.plot(table, ep, out / f"s_{name}.png", params)


def test_generic_modality_docs(tmp_path):
    ep = _epoch()
    data = tmp_path / "data"
    _write_speed_segments(data, ep)
    parts, empty = cb.segment_parts(data, "s")["speed"]
    out = tmp_path / "results" / "s" / "speed"
    plot_info = _collect(parts, out, ep, "speed", {})
    readme, meta_path = docs.write_modality_docs(out, "speed", ep, {}, parts=parts, empty=empty,
                                                 plot_info=plot_info, num_segments=4, segment_hours=1)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# s: speed")
    assert "| `speed_m_s` | float32 | m/s | test |" in text  # from the table's own column metadata
    assert "`s_speed.parquet`" in text and "`s_speed.npy`" in text and "## Time" in text
    meta = json.loads(meta_path.read_text())
    assert {"export", "software", "codeocean", "epoch", "parameters", "segments", "files", "summary",
            "checks"} <= set(meta)
    assert meta["modality"]["described_by"] == "describe_generic"
    assert meta["summary"]["rows"] == 80
    assert [s["segment"] for s in meta["segments"]["inputs"]] == [0, 1, 2]
    assert meta["checks"]["harp_time_s_in_order"] and meta["checks"]["segments_missing"] == 1
    assert meta["files"]["s_speed.parquet"]["rows"] == 80
    assert meta["files"]["s_speed.npy"]["shape"] == [80]
    assert "README.md" not in meta["files"]


def _poke_part(path, ep, segment, rows):
    cols = cb.MODALITIES["poke"].all_columns
    df = pd.DataFrame(rows)
    for c in ("end_harp_s", "poke_duration_s", "final_valve_open_s"):
        df[c] = df[c] if c in df else np.nan
    df["sort_time_s"] = ep.sort_time(df["harp_time_s"])
    df["in_ephys"] = ep.in_ephys(df["harp_time_s"])
    info = {"fluidics_version": "v1", "experiment_type": "bonhoeffer", "pokes": 0,
            "pokes_dropped_no_beam_break": segment + 1, "files": [f"DelphiController_32_{segment}.bin"]}
    cb.write_part(df, path / f"{cb.part_name('s', 'poke', segment)}{cb.PART_SUFFIX}", cols, ep, "poke", info)


def test_poke_docs(tmp_path):
    ep = _epoch()
    data = tmp_path / "data"
    data.mkdir()
    poke = {"event": "poke", "poke_duration_s": 0.2, "final_valve_open_s": 0.19}
    _poke_part(data, ep, 0, [
        {"harp_time_s": T0 + 0.001, "event": "initial", "odor_valve": 2, "odor_name": "blank"},
        {**poke, "harp_time_s": T0 + 1.0, "odor_valve": 2, "odor_name": "blank"},
        {**poke, "harp_time_s": T0 + 2.0, "odor_valve": 3, "odor_name": "pinene"},
        {"harp_time_s": T0, "event": "recording", "end_harp_s": T0 + 5.0, "odor_valve": -1, "odor_name": ""}])
    _poke_part(data, ep, 1, [
        {**poke, "harp_time_s": T0 + 3605.0, "odor_valve": 3, "odor_name": "pinene"},
        {"harp_time_s": T0 + 3600.0, "event": "recording", "end_harp_s": T0 + 3610.0, "odor_valve": -1,
         "odor_name": ""}])
    parts, empty = cb.segment_parts(data, "s")["poke"]
    out = tmp_path / "results" / "s" / "poke"
    params = {"odor_mapping": "2_blank,3_pinene", "outage_gap_s": 10}
    plot_info = _collect(parts, out, ep, "poke", params, sum_info=cb.MODALITIES["poke"].summed_info)
    readme, meta_path = docs.write_modality_docs(out, "poke", ep, params, parts=parts, empty=empty,
                                                 plot_info=plot_info, num_segments=2)
    text = readme.read_text(encoding="utf-8")
    assert "valve 2 = blank, valve 3 = pinene" in text
    assert "energized together" in text  # the odor delivery time
    assert "| 3 | pinene | 2 | 200 ms | 190 ms |" in text
    meta = json.loads(meta_path.read_text())
    s = meta["summary"]
    assert s["pokes"] == 3 and [c["odor_name"] for c in s["odor_changes"]] == ["blank", "pinene"]
    assert s["pokes_dropped_no_beam_break"] == 3  # summed over the two segments (1 + 2)
    assert s["controller_outages"] >= 1
    assert meta["parameters"]["used"]["odor_mapping"] == {"2": "blank", "3": "pinene"}
    assert meta["segments"]["inputs"][1]["source_files"] == {"count": 1, "first": "DelphiController_32_1.bin",
                                                             "last": "DelphiController_32_1.bin"}


def test_modality_without_samples(tmp_path):
    ep = _epoch()
    out = tmp_path / "s" / "luminance"
    out.mkdir(parents=True)
    (out / "NO_LUMINANCE_SAMPLES.txt").write_text("none\n")
    readme, meta_path = docs.write_modality_docs(out, "luminance", ep, {}, num_segments=3)
    assert "No `luminance` samples in any of the 3 segment(s)" in readme.read_text(encoding="utf-8")
    assert json.loads(meta_path.read_text())["summary"]["rows"] == 0


@pytest.mark.parametrize("exact_rows", [docs.EXACT_ROWS, 0])
def test_table_stats(tmp_path, monkeypatch, exact_rows):
    """Exact interval percentiles, or binned (about 2%) above EXACT_ROWS."""
    monkeypatch.setattr(docs, "EXACT_ROWS", exact_rows)
    ep = _epoch()
    rng = np.random.default_rng(0)
    h = T0 + np.cumsum(rng.uniform(0.005, 0.015, 1000))
    h[500:] += 30.0  # one gap
    cols = cb.TIME_COLUMNS
    df = pd.DataFrame({"harp_time_s": h, "sort_time_s": ep.sort_time(h), "in_ephys": ep.in_ephys(h)})
    path = cb.write_part(df, tmp_path / "t.parquet", cols, ep, "t")
    stats, checks = docs.table_stats(path, ep)
    iv = stats["row_interval_s"]
    expected = np.percentile(np.diff(h), [5, 50, 95])
    tol = 1e-12 if exact_rows else 0.03
    assert [iv["p5"], iv["median"], iv["p95"]] == pytest.approx(expected, rel=tol)
    assert iv["max"] == pytest.approx(np.diff(h).max()) and iv["over_10x_median"] == 1
    assert stats["rows"] == 1000 and stats["rows_in_ephys"] == int(df["in_ephys"].sum())
    assert checks == {"harp_time_s_in_order": True, "rows_out_of_order": 0, "rows_with_repeated_harp_time": 0,
                      "rows_outside_epoch": 0}


def test_package_version_has_a_commit():
    v = docs.package_version()
    assert v["name"] == docs.PACKAGE and v["version"]
    assert docs.tool_version(v).startswith(v["version"])
