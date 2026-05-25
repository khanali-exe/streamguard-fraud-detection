"""Unit tests for StreamGuard detectors.

Each test builds a tiny synthetic event frame, runs a detector, and asserts on
the flagged user set.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.detectors import (
    MLDetector,
    RESULT_COLUMNS,
    RuleBasedDetector,
    StatisticalDetector,
    build_user_features,
)


def _make_event(user_id: str, track_id: str, ts: datetime, *,
                play: int = 120, length: int = 200,
                country: str = "US", ip: str = "1.1.1.1",
                device: str = "mobile", artist: str = "a1") -> dict:
    return {
        "event_id": f"{user_id}-{ts.isoformat()}-{track_id}",
        "user_id": user_id,
        "track_id": track_id,
        "artist_id": artist,
        "timestamp": ts,
        "play_duration_sec": play,
        "track_length_sec": length,
        "country": country,
        "device_type": device,
        "ip_address": ip,
    }


@pytest.fixture
def base_legit_events() -> pd.DataFrame:
    """A handful of well-behaved users for background variety."""
    start = datetime(2026, 5, 1)
    rows = []
    for u in range(5):
        uid = f"legit_{u}"
        for d in range(10):
            for k in range(3):
                rows.append(_make_event(
                    uid, f"trk_{(u + d + k) % 50}",
                    start + timedelta(days=d, hours=k),
                    play=180, country="US", ip=f"10.0.0.{u}",
                ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def test_rule_detects_skip_spam(base_legit_events):
    start = datetime(2026, 5, 5, 10, 0, 0)
    rows = [_make_event("bot_skip", f"t{i}", start + timedelta(seconds=i * 10),
                        play=10, length=200, ip="9.9.9.9")
            for i in range(600)]
    events = pd.concat([base_legit_events, pd.DataFrame(rows)], ignore_index=True)

    result = RuleBasedDetector().detect(events)
    assert list(result.columns) == RESULT_COLUMNS
    flagged = set(result.loc[result["reason"] == "skip_spam", "user_id"])
    assert "bot_skip" in flagged


def test_rule_detects_loop_bot(base_legit_events):
    start = datetime(2026, 5, 6, 9, 0, 0)
    rows = [_make_event("loop_user", "fav_track",
                        start + timedelta(seconds=i * 60), play=150)
            for i in range(150)]
    events = pd.concat([base_legit_events, pd.DataFrame(rows)], ignore_index=True)

    result = RuleBasedDetector().detect(events)
    flagged = set(result.loc[result["reason"] == "loop_bot", "user_id"])
    assert "loop_user" in flagged
    # Legit users should not trip this rule
    assert all(not uid.startswith("legit_") for uid in flagged)


def test_rule_detects_geo_hopper(base_legit_events):
    start = datetime(2026, 5, 7, 14, 0, 0)
    countries = ["US", "GB", "DE", "FR", "JP", "BR"]
    rows = [_make_event("geo_user", f"t{i}",
                        start + timedelta(minutes=i * 5),
                        country=c, ip=f"5.5.5.{i}")
            for i, c in enumerate(countries)]
    events = pd.concat([base_legit_events, pd.DataFrame(rows)], ignore_index=True)

    result = RuleBasedDetector().detect(events)
    flagged = set(result.loc[result["reason"] == "geo_hopper", "user_id"])
    assert "geo_user" in flagged


def test_statistical_detector_returns_schema(base_legit_events):
    # Build a wider legit population (variance is needed for IQR/z to be meaningful),
    # then inject one clear outlier with abnormally high volume and short plays.
    extra_legit = []
    base = datetime(2026, 5, 1)
    for u in range(30):
        uid = f"legit_pop_{u}"
        for i in range(20 + u):
            extra_legit.append(_make_event(
                uid, f"t{i % 40}", base + timedelta(hours=i),
                play=150, length=200, ip=f"7.7.7.{u}",
            ))
    outlier = [_make_event("outlier", f"t{i % 5}",
                           base + timedelta(seconds=i * 10),
                           play=8, length=200, ip="6.6.6.6")
               for i in range(5000)]
    events = pd.concat([base_legit_events, pd.DataFrame(extra_legit),
                        pd.DataFrame(outlier)], ignore_index=True)
    result = StatisticalDetector().detect(events)
    assert list(result.columns) == RESULT_COLUMNS
    assert "outlier" in set(result["user_id"])


def test_ml_detector_flags_anomalies(base_legit_events):
    # Inject an obvious anomaly
    extra = [_make_event("anom", f"t{i % 3}",
                         datetime(2026, 5, 1) + timedelta(seconds=i * 5),
                         play=8, length=200)
             for i in range(3000)]
    events = pd.concat([base_legit_events, pd.DataFrame(extra)], ignore_index=True)
    result = MLDetector(contamination=0.1).detect(events)
    assert list(result.columns) == RESULT_COLUMNS
    assert "anom" in set(result["user_id"])
    assert (result["confidence_score"] >= 0).all()
    assert (result["confidence_score"] <= 1).all()


def test_build_user_features_shape(base_legit_events):
    feats = build_user_features(base_legit_events)
    assert "streams_per_day" in feats.columns
    assert (feats["total_streams"] > 0).all()
    assert feats.index.name == "user_id"
