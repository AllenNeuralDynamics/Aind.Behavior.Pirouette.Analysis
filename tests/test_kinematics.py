"""Unit tests for :mod:`pirouette_data.kinematics` (pure, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pirouette_data import kinematics


# ---------------------------------------------------------------------------
# commutator_heading_estimate
# ---------------------------------------------------------------------------
def test_heading_quarter_turns():
    turns = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    out = kinematics.commutator_heading_estimate(turns, reference_value=0.0)
    np.testing.assert_allclose(out, [0.0, 90.0, 180.0, 270.0, 0.0])


def test_heading_reference_defaults_to_first():
    turns = np.array([10.0, 10.25, 10.5])
    out = kinematics.commutator_heading_estimate(turns)  # reference = 10.0
    np.testing.assert_allclose(out, [0.0, 90.0, 180.0])


def test_heading_reference_subtraction():
    turns = np.array([183.5, 183.75, 184.0, 183.25])
    out = kinematics.commutator_heading_estimate(turns, reference_value=183.5)
    np.testing.assert_allclose(out, [0.0, 90.0, 180.0, 270.0])


def test_heading_offset_applied_and_wrapped():
    turns = np.array([0.0, 0.25, 0.75])
    out = kinematics.commutator_heading_estimate(
        turns, reference_value=0.0, offset_deg=90.0
    )
    np.testing.assert_allclose(out, [90.0, 180.0, 0.0])


def test_heading_negative_net_wraps_positive():
    turns = np.array([0.0, -0.25, -0.5])
    out = kinematics.commutator_heading_estimate(turns, reference_value=0.0)
    np.testing.assert_allclose(out, [0.0, 270.0, 180.0])


def test_heading_direction_flip():
    turns = np.array([0.0, 0.25, 0.5])
    out = kinematics.commutator_heading_estimate(
        turns, reference_value=0.0, direction=-1
    )
    np.testing.assert_allclose(out, [0.0, 270.0, 180.0])


def test_heading_multiple_full_turns_wrap():
    turns = np.array([0.0, 2.25, 5.5])  # many revolutions
    out = kinematics.commutator_heading_estimate(turns, reference_value=0.0)
    np.testing.assert_allclose(out, [0.0, 90.0, 180.0])


def test_heading_output_range():
    rng = np.linspace(-5, 5, 101)
    out = kinematics.commutator_heading_estimate(rng, reference_value=0.0)
    assert np.all(out >= 0.0) and np.all(out < 360.0)


# ---------------------------------------------------------------------------
# ear-based offset calibration
# ---------------------------------------------------------------------------
def _ear_frame(lx, ly, rx, ry, like=1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "left_ear_x": [lx],
            "left_ear_y": [ly],
            "left_ear_likelihood": [like],
            "right_ear_x": [rx],
            "right_ear_y": [ry],
            "right_ear_likelihood": [like],
        }
    )


def test_offset_facing_up():
    # Ears horizontal (left at x=0, right at x=10, same y). Nose (forward) is the
    # +90 deg CCW rotation of left->right -> points up -> 90 deg (standard quadrant).
    df = _ear_frame(0.0, 0.0, 10.0, 0.0)
    assert kinematics.heading_offset_from_ears(df) == pytest.approx(90.0)


def test_offset_facing_right():
    # In image coords (y down): right ear below left ear -> forward points +x (right).
    df = _ear_frame(0.0, 0.0, 0.0, 10.0)
    assert kinematics.heading_offset_from_ears(df) == pytest.approx(0.0)


def test_offset_forward_sign_flips_180():
    df = _ear_frame(0.0, 0.0, 10.0, 0.0)
    a = kinematics.heading_offset_from_ears(df, forward_sign=1)
    b = kinematics.heading_offset_from_ears(df, forward_sign=-1)
    assert abs(((a - b) % 360.0) - 180.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# first_valid_ear_frame
# ---------------------------------------------------------------------------
def test_first_valid_ear_frame_skips_low_likelihood():
    df = pd.DataFrame(
        {
            "left_ear_x": [1.0, 2.0, 3.0],
            "left_ear_y": [1.0, 2.0, 3.0],
            "left_ear_likelihood": [0.1, 0.9, 0.9],
            "right_ear_x": [1.0, 2.0, 3.0],
            "right_ear_y": [1.0, 2.0, 3.0],
            "right_ear_likelihood": [0.9, 0.2, 0.9],
        }
    )
    # frame 0: left below threshold; frame 1: right below threshold; frame 2 ok.
    assert kinematics.first_valid_ear_frame(df, likelihood_threshold=0.5) == 2


def test_first_valid_ear_frame_skips_nan():
    df = _ear_frame(np.nan, 0.0, 10.0, 0.0)
    df = pd.concat([df, _ear_frame(0.0, 0.0, 10.0, 0.0)], ignore_index=True)
    assert kinematics.first_valid_ear_frame(df) == 1


def test_first_valid_ear_frame_raises_when_none():
    df = _ear_frame(0.0, 0.0, 10.0, 0.0, like=0.0)
    with pytest.raises(ValueError):
        kinematics.first_valid_ear_frame(df, likelihood_threshold=0.5)


def test_first_valid_ear_frame_missing_columns():
    df = pd.DataFrame({"left_ear_x": [0.0]})
    with pytest.raises(KeyError):
        kinematics.first_valid_ear_frame(df)


# ---------------------------------------------------------------------------
# ear_heading_estimate (per-frame)
# ---------------------------------------------------------------------------
def _ear_series(lx, ly, rx, ry, like):
    return pd.DataFrame(
        {
            "left_ear_x": lx,
            "left_ear_y": ly,
            "left_ear_likelihood": like,
            "right_ear_x": rx,
            "right_ear_y": ry,
            "right_ear_likelihood": like,
        }
    )


def test_ear_heading_per_frame_values():
    # Frame 0: ears horizontal -> facing up (90). Frame 1: right ear below left
    # (image y down) -> facing right (0).
    df = _ear_series(
        lx=[0.0, 0.0], ly=[0.0, 0.0], rx=[10.0, 0.0], ry=[0.0, 10.0], like=[1.0, 1.0]
    )
    out = kinematics.ear_heading_estimate(df)
    np.testing.assert_allclose(out, [90.0, 0.0])


def test_ear_heading_output_in_range():
    rng = np.random.default_rng(0)
    n = 200
    df = _ear_series(
        lx=rng.normal(size=n),
        ly=rng.normal(size=n),
        rx=rng.normal(size=n) + 5,
        ry=rng.normal(size=n),
        like=np.ones(n),
    )
    out = kinematics.ear_heading_estimate(df)
    assert np.all(out >= 0.0) and np.all(out < 360.0)


def test_ear_heading_interpolates_missing():
    # Middle frame has a low-likelihood ear -> should be filled by interpolation
    # between the two valid neighbours (both at 90 deg -> stays 90).
    df = _ear_series(
        lx=[0.0, 0.0, 0.0],
        ly=[0.0, 0.0, 0.0],
        rx=[10.0, 10.0, 10.0],
        ry=[0.0, 0.0, 0.0],
        like=[1.0, 0.0, 1.0],
    )
    out = kinematics.ear_heading_estimate(df, likelihood_threshold=0.5)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out, [90.0, 90.0, 90.0])


def test_ear_heading_circular_interpolation_shortest_path():
    # Neighbours at 350 and 10 deg -> shortest-path midpoint is 0, not 180.
    heading = np.array([350.0, np.nan, 10.0])
    filled = kinematics._interpolate_circular(heading)
    # 0 deg and 360 deg are the same angle; compare circularly.
    d = filled[1] % 360.0
    assert min(d, 360.0 - d) == pytest.approx(0.0, abs=1e-6)


def test_ear_heading_no_interpolation_keeps_nan():
    df = _ear_series(
        lx=[0.0, 0.0], ly=[0.0, 0.0], rx=[10.0, 10.0], ry=[0.0, 0.0], like=[1.0, 0.0]
    )
    out = kinematics.ear_heading_estimate(
        df, likelihood_threshold=0.5, interpolate=False
    )
    assert not np.isnan(out[0]) and np.isnan(out[1])


def test_append_ear_heading_adds_column():
    df = _ear_series(
        lx=[0.0, 0.0], ly=[0.0, 0.0], rx=[10.0, 10.0], ry=[0.0, 0.0], like=[1.0, 1.0]
    )
    out = kinematics.append_ear_heading(df)
    assert "ear_heading_deg" in out.columns
    assert "ear_heading_deg" not in df.columns  # original untouched
    np.testing.assert_allclose(out["ear_heading_deg"], [90.0, 90.0])


def test_interpolate_circular_edge_fill():
    # Leading/trailing NaNs -> filled with nearest valid value.
    heading = np.array([np.nan, 45.0, np.nan])
    filled = kinematics._interpolate_circular(heading)
    np.testing.assert_allclose(filled, [45.0, 45.0, 45.0])


# ---------------------------------------------------------------------------
# ear_midpoint
# ---------------------------------------------------------------------------
def _moving_ears_df(n=11, dt=0.1, step_x=1.0, like=1.0):
    """Rigid ears translating in +x. Facing = +x (right): left above right in y.

    Ears at left=(x_t, 0), right=(x_t, 10) (image coords, mm) -> orthogonal points
    +x, so the animal faces right and moves forward when x increases.
    """
    x = np.arange(n, dtype="float64") * step_x
    return pd.DataFrame(
        {
            "harp_time": np.arange(n, dtype="float64") * dt,
            "left_ear_x_mm": x.copy(),
            "left_ear_y_mm": np.zeros(n),
            "left_ear_likelihood": np.full(n, like),
            "right_ear_x_mm": x.copy(),
            "right_ear_y_mm": np.full(n, 10.0),
            "right_ear_likelihood": np.full(n, like),
        }
    )


def test_ear_midpoint_both_present():
    df = _moving_ears_df(n=3, step_x=2.0)
    mx, my = kinematics.ear_midpoint(df)
    np.testing.assert_allclose(mx, [0.0, 2.0, 4.0])
    np.testing.assert_allclose(my, [5.0, 5.0, 5.0])  # midpoint of y=0 and y=10


def test_ear_midpoint_uses_present_ear():
    df = _moving_ears_df(n=3, step_x=2.0)
    df.loc[1, "right_ear_likelihood"] = 0.0  # right missing at frame 1
    mx, my = kinematics.ear_midpoint(df, likelihood_threshold=0.5)
    # frame 1 falls back to the left ear position (y = 0), not the midpoint (y=5)
    np.testing.assert_allclose(my, [5.0, 0.0, 5.0])
    np.testing.assert_allclose(mx, [0.0, 2.0, 4.0])


def test_ear_midpoint_interpolates_when_both_missing():
    df = _moving_ears_df(n=3, step_x=2.0)
    df.loc[1, ["left_ear_likelihood", "right_ear_likelihood"]] = 0.0
    mx, my = kinematics.ear_midpoint(df, likelihood_threshold=0.5)
    assert not np.isnan(mx).any() and not np.isnan(my).any()
    assert mx[1] == pytest.approx(2.0)  # linear between 0 and 4
    assert my[1] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# ear_velocity_estimate / append_ear_velocity
# ---------------------------------------------------------------------------
def test_velocity_forward_positive():
    # Facing +x and moving +x at 1 mm / 0.1 s = 10 mm/s -> +10.
    df = _moving_ears_df(n=11, dt=0.1, step_x=1.0)
    inst, smooth = kinematics.ear_velocity_estimate(df, smoothing_sigma=0.0)
    np.testing.assert_allclose(inst, 10.0)
    np.testing.assert_allclose(smooth, 10.0)


def test_velocity_backward_negative():
    # Facing +x but moving -x -> negative (backward).
    df = _moving_ears_df(n=11, dt=0.1, step_x=-1.0)
    inst, _ = kinematics.ear_velocity_estimate(df, smoothing_sigma=0.0)
    np.testing.assert_allclose(inst, -10.0)


def test_velocity_projection_ignores_lateral():
    # Facing +x, moving purely in +y (lateral). projection -> ~0; signed_speed -> full.
    df = _moving_ears_df(n=11, dt=0.1, step_x=0.0)
    # move both ears in +y over time
    df["left_ear_y_mm"] = df["left_ear_y_mm"] + np.arange(11) * 1.0
    df["right_ear_y_mm"] = df["right_ear_y_mm"] + np.arange(11) * 1.0
    proj, _ = kinematics.ear_velocity_estimate(
        df, method="projection", smoothing_sigma=0.0
    )
    np.testing.assert_allclose(proj, 0.0, atol=1e-9)
    speed, _ = kinematics.ear_velocity_estimate(
        df, method="signed_speed", smoothing_sigma=0.0
    )
    np.testing.assert_allclose(np.abs(speed), 10.0)


def test_velocity_units_scale_with_dt():
    df = _moving_ears_df(n=11, dt=0.05, step_x=1.0)  # 1 mm / 0.05 s = 20 mm/s
    inst, _ = kinematics.ear_velocity_estimate(df, smoothing_sigma=0.0)
    np.testing.assert_allclose(inst, 20.0)


def test_velocity_smoothing_preserves_constant():
    df = _moving_ears_df(n=51, dt=0.1, step_x=1.0)
    inst, smooth = kinematics.ear_velocity_estimate(df, smoothing_sigma=1.5)
    # A constant velocity is unchanged by Gaussian smoothing (interior).
    np.testing.assert_allclose(smooth[10:-10], 10.0, atol=1e-6)


def test_append_ear_velocity_columns():
    df = _moving_ears_df(n=11, dt=0.1, step_x=1.0)
    out = kinematics.append_ear_velocity(df, smoothing_sigma=0.05)
    assert "ear_velocity_mm_s" in out.columns
    assert "ear_velocity_smooth_mm_s" in out.columns
    assert "ear_velocity_mm_s" not in df.columns  # input untouched
    np.testing.assert_allclose(out["ear_velocity_mm_s"], 10.0)


def test_velocity_missing_time_column_raises():
    df = _moving_ears_df(n=5)
    df = df.drop(columns=["harp_time"])
    with pytest.raises(KeyError):
        kinematics.ear_velocity_estimate(df)


def test_velocity_bad_method_raises():
    df = _moving_ears_df(n=5)
    with pytest.raises(ValueError):
        kinematics.ear_velocity_estimate(df, method="nope")


# ---------------------------------------------------------------------------
# BNO055: parsing and timing by the ONIX clock
# ---------------------------------------------------------------------------
_BNO_HEADER = (
    "Seconds,Value.EulerAngle.Yaw,Value.EulerAngle.Pitch,Value.EulerAngle.Roll,"
    "Value.Quaternion.X,Value.Quaternion.Y,Value.Quaternion.Z,Value.Quaternion.W,"
    "Value.Quaternion.IsIdentity,Value.Acceleration.X,Value.Acceleration.Y,"
    "Value.Acceleration.Z,Value.Gravity.X,Value.Gravity.Y,Value.Gravity.Z,"
    "Value.Temperature,Value.Calibration,Value.Clock,Value.HubClock"
)


def _bno_row(seconds, x, clock, calibration="MagnetometerFull, AccelerometerLow, GyroscopeFull"):
    # Value.Calibration is unquoted and holds a variable number of commas
    return f"{seconds},1,2,3,0,0,0,1,False,{x},{x + 1},{x + 2},0,0,9.8,40,{calibration},{clock},0"


def test_parse_bno_ragged_rows_and_clock():
    rows = [
        _bno_row(100.0, 0.5, 1000),
        _bno_row(100.01, 1.5, 3500, calibration="None"),
        _bno_row(100.02, 2.5, 6000, calibration="A, B, C, D"),
    ]
    raw = ("\n".join([_BNO_HEADER, *rows]) + "\n").encode()
    acc = kinematics.parse_bno_acceleration(raw)
    assert list(acc.columns) == ["seconds", "x", "y", "z", "clock"]
    np.testing.assert_array_equal(acc["clock"], [1000, 3500, 6000])
    np.testing.assert_allclose(acc["x"], [0.5, 1.5, 2.5])
    np.testing.assert_allclose(acc["z"], [2.5, 3.5, 4.5])
    np.testing.assert_allclose(acc["seconds"], [100.0, 100.01, 100.02])


def test_parse_bno_drops_a_row_cut_off_mid_write():
    raw = "\n".join([_BNO_HEADER, _bno_row(100.0, 0.5, 1000), _bno_row(100.01, 1.5, 3500)[:-12]]).encode()
    acc = kinematics.parse_bno_acceleration(raw)
    assert len(acc) == 1 and acc["clock"].iloc[0] == 1000


def test_parse_bno_empty():
    acc = kinematics.parse_bno_acceleration((_BNO_HEADER + "\n").encode())
    assert acc.empty and list(acc.columns) == ["seconds", "x", "y", "z", "clock"]


def test_harp_sync_sources():
    s = "s3://bucket/session/behavior/OnixBNO055Data/OnixBNO055Data_2026-06-09T20-00-00.csv"
    assert kinematics.harp_sync_sources(s) == [
        "s3://bucket/session/behavior/OnixHarpSyncData/OnixHarpSyncData_2026-06-09T20-00-00.csv",
        "s3://bucket/session/ecephys/OnixHarpSyncData/OnixHarpSyncData_2026-06-09T20-00-00.csv",
    ]


def _write_sync(path, rows):
    lines = ["Seconds,Value.Clock,Value.HubClock,Value.HarpTime"]
    lines += [f"{logged},{clock},{clock - 25},{harp}" for logged, clock, harp in rows]
    path.write_text("\n".join(lines) + "\n")


def test_onix_clock_to_harp_interpolates_and_extrapolates(tmp_path):
    # 250 ticks per Harp second; Seconds (logged) late by 20 ms and 11 s
    _write_sync(tmp_path / "s.csv", [(10.02, 1000, 10), (11.02, 1250, 11), (23.0, 1500, 12)])
    sync = kinematics.read_harp_sync(tmp_path / "s.csv")
    t = kinematics.onix_clock_to_harp([1125, 1000, 750, 1750, 0], sync)
    np.testing.assert_allclose(t[:4], [10.5, 10.0, 9.0, 13.0])
    assert np.isnan(t[4])
    assert np.isnan(kinematics.onix_clock_to_harp([1125], None)).all()


def test_read_harp_sync_missing_or_short(tmp_path):
    assert kinematics.read_harp_sync(tmp_path / "missing.csv") is None
    _write_sync(tmp_path / "one.csv", [(10.0, 1000, 10)])
    assert kinematics.read_harp_sync(tmp_path / "one.csv") is None


def test_read_bno_timed_by_onix_clock(tmp_path):
    behavior = tmp_path / "session" / "behavior"
    (behavior / "OnixBNO055Data").mkdir(parents=True)
    (behavior / "OnixHarpSyncData").mkdir()
    name = "2026-06-09T20-00-00.csv"
    rows = [_bno_row(10.502, 0.5, 1125), _bno_row(10.0 - 1.0, 1.5, 1250)]  # second: 1 s early
    (behavior / "OnixBNO055Data" / f"OnixBNO055Data_{name}").write_text("\n".join([_BNO_HEADER, *rows]) + "\n")
    bno = str(behavior / "OnixBNO055Data" / f"OnixBNO055Data_{name}")

    # No sync file yet: Seconds kept, flagged
    acc = kinematics.read_bno_acceleration(bno, time="onix_clock")
    assert not acc["timed_by_clock"].any()
    np.testing.assert_allclose(acc["seconds"], acc["logged_seconds"])

    _write_sync(behavior / "OnixHarpSyncData" / f"OnixHarpSyncData_{name}", [(10.02, 1000, 10), (11.02, 1250, 11)])
    acc = kinematics.read_bno_acceleration(bno, time="onix_clock")
    assert acc["timed_by_clock"].all()
    np.testing.assert_allclose(acc["seconds"], [10.5, 11.0])
    np.testing.assert_allclose(acc["logged_seconds"], [10.502, 9.0])
    # The default keeps the file's Seconds
    np.testing.assert_allclose(kinematics.read_bno_acceleration(bno)["seconds"], [10.502, 9.0])
    with pytest.raises(ValueError):
        kinematics.read_bno_acceleration(bno, time="nope")


def test_read_bno_falls_back_to_the_ecephys_sync_copy(tmp_path):
    session = tmp_path / "session"
    (session / "behavior" / "OnixBNO055Data").mkdir(parents=True)
    (session / "ecephys" / "OnixHarpSyncData").mkdir(parents=True)
    name = "2026-06-09T20-00-00.csv"
    (session / "behavior" / "OnixBNO055Data" / f"OnixBNO055Data_{name}").write_text(
        "\n".join([_BNO_HEADER, _bno_row(10.5, 0.5, 1125)]) + "\n")
    _write_sync(session / "ecephys" / "OnixHarpSyncData" / f"OnixHarpSyncData_{name}",
                [(10.02, 1000, 10), (11.02, 1250, 11)])
    acc = kinematics.read_bno_acceleration(
        str(session / "behavior" / "OnixBNO055Data" / f"OnixBNO055Data_{name}"), time="onix_clock")
    assert acc["timed_by_clock"].all()
    np.testing.assert_allclose(acc["seconds"], [10.5])
