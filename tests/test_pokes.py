"""pirouette_data.pokes and the poke modality of pirouette_data.chronic_behavior."""

import json

import numpy as np
import pandas as pd
import pytest

from pirouette_data import chronic_behavior as cb
from pirouette_data import pokes


def _reg(rows):
    t, v = zip(*rows) if rows else ((), ())
    return pd.DataFrame({"t": np.asarray(t, dtype="float64"), "value": np.asarray(v, dtype="int64")})


def _session(layout, odor_valve, t0=100.0):
    """One delivered poke and the post-poke flush, as the controller logs them."""
    f, o = 1 << layout.final_valve, 1 << odor_valve
    valve = _reg([(t0 - 50, o), (t0 + 0.0001, o | f), (t0 + 1.0, o), (t0 + 1.02, 2), (t0 + 1.03, 2 | f),
                  (t0 + 1.0302, 0), (t0 + 1.15, o)])
    poke = _reg([(t0, 1)])
    raw = _reg([(t0 - 0.01, 1), (t0 + 1.01, 0)])
    return valve, poke, raw


def test_parse_odor_mapping():
    assert pokes.parse_odor_mapping('"3_cis-3-hexenol", "4_pinene"') == {3: "cis-3-hexenol", 4: "pinene"}
    assert pokes.parse_odor_mapping("3_cis-3-hexenol,4_pinene") == {3: "cis-3-hexenol", 4: "pinene"}
    assert pokes.parse_odor_mapping("5_2,3-butanedione, 6_air") == {5: "2,3-butanedione", 6: "air"}
    assert pokes.parse_odor_mapping({"3": "x"}) == {3: "x"}
    assert pokes.parse_odor_mapping("") == {} and pokes.parse_odor_mapping(None) == {}
    with pytest.raises(ValueError):
        pokes.parse_odor_mapping("pinene")
    with pytest.raises(ValueError):
        pokes.parse_odor_mapping("3_a, 3_b")


def test_poke_params():
    p = pokes.poke_params({})
    assert (p["fluidics_version"], p["experiment_type"], p["tau_s"]) == ("v1", "bonhoeffer", pokes.DEFAULT_TAU_S)
    assert pokes.poke_params({"fluidics_version": "V2", "tau_s": "600"})["tau_s"] == 600.0
    with pytest.raises(ValueError):
        pokes.poke_params({"experiment_type": "nope"})
    with pytest.raises(ValueError):  # valve 3 is the final valve in v2
        pokes.poke_params({"fluidics_version": "v2", "odor_mapping": "3_pinene"})


@pytest.mark.parametrize("version,odor_valve", [("v1", 3), ("v2", 5)])
def test_extract_pokes(version, odor_valve):
    layout = pokes.FLUIDICS[version]
    valve, poke, raw = _session(layout, odor_valve)
    df = pokes.extract_pokes(valve, poke, raw, layout, {odor_valve: "pinene"})
    assert len(df) == 1
    row = df.iloc[0]
    assert row["harp_time_s"] == 100.0
    assert row["poke_duration_s"] == pytest.approx(1.02)
    assert row["final_valve_open_s"] == pytest.approx(0.9999)  # the flush opening is not a delivery
    assert (row["odor_valve"], row["odor_name"]) == (odor_valve, "pinene")


def test_poke_without_delivery():
    layout = pokes.FLUIDICS["v1"]
    df = pokes.extract_pokes(_reg([(0.0, 4)]), _reg([(10.0, 1)]), _reg([(9.99, 1), (10.5, 0)]), layout, {})
    assert df.iloc[0]["odor_valve"] == pokes.NO_ODOR and df.iloc[0]["odor_name"] == "none"
    assert np.isnan(df.iloc[0]["final_valve_open_s"])


def test_poke_outside_beam_break_dropped():
    """As in delphi-data: a poke counts only with onset <= poke <= release."""
    layout = pokes.FLUIDICS["v1"]
    valve = _reg([(0.0, 4)])
    raw = _reg([(9.99, 1), (10.5, 0), (20.0, 1), (20.5, 0)])
    # 5.0: no break before it; 15.0: after the first break's release; 20.5: at the release (kept)
    df = pokes.extract_pokes(valve, _reg([(5.0, 1), (10.0, 1), (15.0, 1), (20.5, 1)]), raw, layout, {})
    assert df["harp_time_s"].tolist() == [10.0, 20.5]
    assert df["poke_duration_s"].tolist() == pytest.approx([0.51, 0.5])
    assert df.attrs["dropped_t"].tolist() == [5.0, 15.0]


def test_odor_at():
    ch = pd.DataFrame({"harp_time_s": [0.0, 50.1], "odor_valve": [2, 3], "odor_name": ["a", "valve3"]})
    valves, names = pokes.odor_at([-1.0, 10.0, 51.0], ch)
    assert valves.tolist() == [pokes.NO_ODOR, 2, 3] and names.tolist() == ["none", "a", "valve3"]


def test_delivered_odor_changes():
    pk = pd.DataFrame({"harp_time_s": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                       "odor_valve": [2, 2, -1, 3, 3, 2], "odor_name": ["a", "a", "none", "b", "b", "a"]})
    assert pokes.delivered_odor_changes(pk)["harp_time_s"].tolist() == [1.0, 4.0, 6.0]
    # The odor delivered before these pokes: a repeat of it is not a change
    assert pokes.delivered_odor_changes(pk, initial_valve=2)["harp_time_s"].tolist() == [4.0, 6.0]


def test_controller_outages():
    beats = np.r_[np.arange(0, 100), np.arange(130, 200), np.arange(203, 300)]  # gaps of 31 s and 4 s
    runs = pokes.recording_runs(beats, gap_s=10)  # the 4 s gap is under the threshold
    assert runs.tolist() == [[0, 100], [130, 300]]
    # Runs clipped at a segment boundary (200) are merged back
    assert pokes.merge_runs([[0, 100], [130, 200], [200, 300]], 10).tolist() == [[0, 100], [130, 300]]
    gaps = pokes.outages(runs, -50, 400, 10)
    assert gaps.tolist() == [[-50, 0], [100, 130], [300, 400]]
    assert pokes.in_intervals([-1, 0, 99.9, 100, 129, 130, 350], gaps).tolist() == [
        True, False, False, True, True, False, True]
    assert pokes.outages(np.zeros((0, 2)), 0, 10, 5).tolist() == [[0, 10]]


def test_exponential_rate_is_exact():
    t = np.array([3.0, 7.5, 7.6, 40.0])
    grid = np.arange(0.0, 100.0, 2.0)
    tau = 15.0
    expected = [(np.exp(-(g - t[t <= g]) / tau)).sum() / tau for g in grid]
    np.testing.assert_allclose(pokes.exponential_rate(t, grid, tau), expected, rtol=1e-12)
    # events before the grid start count
    np.testing.assert_allclose(pokes.exponential_rate(t, grid[5:], tau), expected[5:], rtol=1e-12)


def test_dispatch_poke_params(tmp_path):
    from test_chronic_behavior import _alignment

    data = tmp_path / "data"
    data.mkdir()
    (data / "timestamps_rec_group0.json").write_text(json.dumps(_alignment()))
    (data / "job_0.json").write_text(json.dumps({"recording_dict": {}, "recording_name": "rec_group0",
                                                 "session_name": "s", "session_s3_path": "s3://b/s"}))
    jobs = cb.dispatch(data, tmp_path / "out", 1, {"poke": {"odor_mapping": "3_pinene"}})
    poke = json.loads(jobs[0].read_text())["modalities"]["poke"]
    assert poke["odor_mapping"] == {"3": "pinene"} and poke["fluidics_version"] == "v1"
    jobs = cb.dispatch(data, tmp_path / "out2", 1, {"poke": {"experiment_type": "seinfeld"}, "luminance": {}})
    assert list(json.loads(jobs[0].read_text())["modalities"]) == ["luminance"]
    with pytest.raises(ValueError):
        cb.dispatch(data, tmp_path / "out3", 1, {"poke": {"fluidics_version": "v3"}})


def test_missing_delphi_controller_is_skipped(tmp_path, caplog):
    from test_chronic_behavior import _epoch

    ep = _epoch()
    ep.session_s3_path = str(tmp_path / "session")  # no behavior/DelphiController
    job = {"segment_index": 0, "files_from_harp_s": 0.0, "files_to_harp_s": 1e12, "modalities": {"poke": {}}}
    with caplog.at_level("WARNING"):
        assert cb.MODALITIES["poke"].compute_segment(job, ep, tmp_path) is None
    assert "poke analyses skipped" in caplog.text
