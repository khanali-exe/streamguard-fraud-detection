"""Fraud detectors for StreamGuard.

Three independent strategies, each returning a uniform DataFrame schema:
``user_id, detection_method, reason, confidence_score``.

- :class:`RuleBasedDetector` — hardcoded thresholds per fraud pattern.
- :class:`StatisticalDetector` — per-user features, flag IQR + z-score outliers.
- :class:`MLDetector` — Isolation Forest on the same engineered features.

None of the detectors consume the ``is_fraud`` ground-truth column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RESULT_COLUMNS = ["user_id", "detection_method", "reason", "confidence_score"]

FEATURE_COLUMNS = [
    "total_streams",
    "streams_per_day",
    "unique_tracks",
    "unique_artists",
    "country_count",
    "ip_count",
    "avg_play_pct",
    "short_play_ratio",
    "max_same_track_plays",
    "max_streams_in_hour",
    "max_countries_in_hour",
]


# --------------------------------------------------------------------------- #
# Shared feature engineering
# --------------------------------------------------------------------------- #
def build_user_features(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-user behavioral features used by Statistical + ML detectors.

    Returns a DataFrame indexed by ``user_id`` with :data:`FEATURE_COLUMNS`.
    """
    df = events.copy()
    df["play_pct"] = (df["play_duration_sec"] / df["track_length_sec"]).clip(0, 1)
    df["is_short"] = (df["play_duration_sec"] < 30).astype(int)
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    grouped = df.groupby("user_id")
    days_active = grouped["timestamp"].apply(lambda s: max(1, (s.max() - s.min()).days + 1))

    base = pd.DataFrame({
        "total_streams": grouped.size(),
        "unique_tracks": grouped["track_id"].nunique(),
        "unique_artists": grouped["artist_id"].nunique(),
        "country_count": grouped["country"].nunique(),
        "ip_count": grouped["ip_address"].nunique(),
        "avg_play_pct": grouped["play_pct"].mean(),
        "short_play_ratio": grouped["is_short"].mean(),
    })
    base["streams_per_day"] = base["total_streams"] / days_active

    # Max plays of any single track for the user
    track_counts = df.groupby(["user_id", "track_id"]).size().rename("c").reset_index()
    base["max_same_track_plays"] = track_counts.groupby("user_id")["c"].max()

    # Max streams + distinct countries within any 1-hour bucket
    hourly = df.groupby(["user_id", "hour_bucket"]).agg(
        streams=("event_id", "size"),
        countries=("country", "nunique"),
    )
    base["max_streams_in_hour"] = hourly.groupby(level=0)["streams"].max()
    base["max_countries_in_hour"] = hourly.groupby(level=0)["countries"].max()

    return base[FEATURE_COLUMNS].fillna(0)


def _empty_result() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


# --------------------------------------------------------------------------- #
# Rule-based
# --------------------------------------------------------------------------- #
@dataclass
class RuleThresholds:
    skip_streams_per_day: int = 400
    skip_short_ratio: float = 0.8
    loop_same_track_plays: int = 100
    geo_countries_per_hour: int = 5
    farm_min_cluster_users: int = 20
    farm_window_minutes: int = 5


class RuleBasedDetector:
    """Hardcoded thresholds for each of the four known fraud patterns."""

    def __init__(self, thresholds: RuleThresholds | None = None) -> None:
        self.t = thresholds or RuleThresholds()

    def detect(self, events: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        rows.extend(self._skip_spam(events))
        rows.extend(self._loop_bot(events))
        rows.extend(self._geo_hopper(events))
        rows.extend(self._coordinated(events))
        if not rows:
            return _empty_result()
        out = pd.DataFrame(rows, columns=RESULT_COLUMNS)
        return out.drop_duplicates(subset=["user_id", "reason"]).reset_index(drop=True)

    # -- pattern-specific helpers -- #
    def _skip_spam(self, events: pd.DataFrame) -> list[dict]:
        df = events.copy()
        df["is_short"] = df["play_duration_sec"] < 30
        df["date"] = df["timestamp"].dt.date
        daily = df.groupby(["user_id", "date"]).agg(
            n=("event_id", "size"),
            short=("is_short", "mean"),
        ).reset_index()
        hits = daily[(daily["n"] >= self.t.skip_streams_per_day)
                     & (daily["short"] >= self.t.skip_short_ratio)]
        flagged = hits["user_id"].unique()
        return [{
            "user_id": uid,
            "detection_method": "rule",
            "reason": "skip_spam",
            "confidence_score": 1.0,
        } for uid in flagged]

    def _loop_bot(self, events: pd.DataFrame) -> list[dict]:
        counts = events.groupby(["user_id", "track_id"]).size()
        flagged = counts[counts >= self.t.loop_same_track_plays].index.get_level_values("user_id").unique()
        return [{
            "user_id": uid,
            "detection_method": "rule",
            "reason": "loop_bot",
            "confidence_score": 1.0,
        } for uid in flagged]

    def _geo_hopper(self, events: pd.DataFrame) -> list[dict]:
        df = events.copy()
        df["hour_bucket"] = df["timestamp"].dt.floor("h")
        hourly = df.groupby(["user_id", "hour_bucket"])["country"].nunique()
        flagged = hourly[hourly >= self.t.geo_countries_per_hour].index.get_level_values("user_id").unique()
        return [{
            "user_id": uid,
            "detection_method": "rule",
            "reason": "geo_hopper",
            "confidence_score": 1.0,
        } for uid in flagged]

    def _coordinated(self, events: pd.DataFrame) -> list[dict]:
        df = events.copy()
        df["subnet"] = df["ip_address"].str.rsplit(".", n=1).str[0]
        df["window"] = df["timestamp"].dt.floor(f"{self.t.farm_window_minutes}min")
        grp = df.groupby(["artist_id", "subnet", "window"])["user_id"].nunique()
        coords = grp[grp >= self.t.farm_min_cluster_users].reset_index()
        if coords.empty:
            return []
        # Pull the actual flagged users back out
        merged = df.merge(coords[["artist_id", "subnet", "window"]],
                          on=["artist_id", "subnet", "window"])
        flagged = merged["user_id"].unique()
        return [{
            "user_id": uid,
            "detection_method": "rule",
            "reason": "coordinated_farm",
            "confidence_score": 1.0,
        } for uid in flagged]


# --------------------------------------------------------------------------- #
# Statistical
# --------------------------------------------------------------------------- #
class StatisticalDetector:
    """Flag users whose engineered features lie far from the population.

    Uses both IQR (1.5×) and z-score (>``z_threshold``). A user is flagged if
    they are an outlier on any high-signal feature.
    """

    HIGH_SIGNAL_FEATURES = [
        "streams_per_day",
        "short_play_ratio",
        "max_same_track_plays",
        "country_count",
        "max_streams_in_hour",
        "max_countries_in_hour",
    ]

    def __init__(self, z_threshold: float = 3.0, iqr_mult: float = 1.5) -> None:
        self.z_threshold = z_threshold
        self.iqr_mult = iqr_mult

    def detect(self, events: pd.DataFrame) -> pd.DataFrame:
        features = build_user_features(events)
        rows: list[dict] = []
        reasons: dict[str, list[str]] = {}
        scores: dict[str, float] = {}

        for col in self.HIGH_SIGNAL_FEATURES:
            series = features[col]
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            iqr_thr = q3 + self.iqr_mult * iqr
            mu, sigma = series.mean(), series.std(ddof=0)
            z_thr = mu + self.z_threshold * sigma if sigma > 0 else float("inf")
            threshold = min(iqr_thr, z_thr) if iqr > 0 else z_thr
            flagged = series[series > threshold]
            for uid, val in flagged.items():
                z = (val - mu) / sigma if sigma > 0 else 0
                reasons.setdefault(uid, []).append(f"{col}_outlier")
                scores[uid] = max(scores.get(uid, 0.0), float(min(1.0, abs(z) / 10)))

        for uid, rs in reasons.items():
            rows.append({
                "user_id": uid,
                "detection_method": "statistical",
                "reason": ";".join(sorted(set(rs))),
                "confidence_score": round(scores[uid], 3),
            })
        if not rows:
            return _empty_result()
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)


# --------------------------------------------------------------------------- #
# ML — Isolation Forest
# --------------------------------------------------------------------------- #
class MLDetector:
    """Unsupervised anomaly detection via Isolation Forest on user features."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.model: IsolationForest | None = None
        self.scaler: StandardScaler | None = None

    def detect(self, events: pd.DataFrame) -> pd.DataFrame:
        features = build_user_features(events)
        if features.empty:
            return _empty_result()

        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(features.values)

        self.model = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X)
        preds = self.model.predict(X)  # -1 = outlier
        # decision_function: lower = more anomalous. Invert + normalize to [0,1].
        raw = -self.model.decision_function(X)
        if raw.max() > raw.min():
            scores = (raw - raw.min()) / (raw.max() - raw.min())
        else:
            scores = np.zeros_like(raw)

        rows = []
        for uid, pred, score in zip(features.index, preds, scores):
            if pred == -1:
                rows.append({
                    "user_id": uid,
                    "detection_method": "ml_isolation_forest",
                    "reason": "anomaly_score_outlier",
                    "confidence_score": round(float(score), 3),
                })
        if not rows:
            return _empty_result()
        return pd.DataFrame(rows, columns=RESULT_COLUMNS).sort_values(
            "confidence_score", ascending=False).reset_index(drop=True)
