"""Tests for analyst workload metrics."""
import pytest

from sa_zd_nids.evaluation.alert_workload import alert_workload


def test_hours_use_occupied_utc_windows_and_honor_offsets():
    result = alert_workload(
        ["benign", "benign", "other", "other"],
        ["alert", "benign", "alert", "benign"],
        "benign",
        ["2026-10-09T08:30:00+01:00", "2026-10-09T07:41:00Z", "2026-10-09T11:30:00Z", "2026-10-09T11:45:00Z"],
    )
    assert result["alerts"] == 2
    assert result["false_alerts"] == 1
    assert result["missed_non_benign_flows"] == 1
    assert result["observed_utc_hours"] == 2
    assert result["false_alerts_per_observed_utc_hour"] == 0.5
    assert result["false_alerts_per_1000_flows"] == 250


def test_without_complete_timezone_aware_input_no_hourly_rate():
    assert alert_workload(["ok"], ["alert"], "ok")["false_alerts_per_observed_utc_hour"] is None
    result = alert_workload(["ok"], ["alert"], "ok", ["2026-10-09"])
    assert result["invalid_or_timezone_missing_timestamps"] == 1
    assert result["false_alerts_per_observed_utc_hour"] is None
    assert alert_workload([], [], "ok")["false_alerts_per_1000_flows"] is None


def test_rejects_unaligned_rows():
    with pytest.raises(ValueError, match="align"):
        alert_workload(["ok"], [], "ok")
