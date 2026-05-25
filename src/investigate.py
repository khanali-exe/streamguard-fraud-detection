"""SQL investigation layer powered by DuckDB.

Each function returns a pandas DataFrame. The DuckDB connection is constructed
once per call to keep callers simple; for heavier interactive use create a
single ``duckdb.connect`` and pass it in via ``con=``.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_PARQUET = "data/streams.parquet"


def _connect(parquet_path: str | Path, con: duckdb.DuckDBPyConnection | None = None
             ) -> duckdb.DuckDBPyConnection:
    if con is not None:
        return con
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE VIEW streams AS SELECT * FROM read_parquet('{parquet_path}')")
    return con


def top_users_by_volume(parquet_path: str | Path = DEFAULT_PARQUET, *,
                        limit: int = 50,
                        con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Users with the highest total stream count and streams/day.

    Useful first pass for "who is loud on the platform" — abnormal volume is
    not itself fraud, but it's how skip-spam and loop bots betray themselves.
    """
    con = _connect(parquet_path, con)
    return con.execute(f"""
        SELECT
            user_id,
            COUNT(*) AS total_streams,
            COUNT(DISTINCT track_id) AS unique_tracks,
            COUNT(*) * 1.0 /
                GREATEST(1, DATE_DIFF('day', MIN(timestamp), MAX(timestamp)) + 1)
                AS streams_per_day
        FROM streams
        GROUP BY user_id
        ORDER BY total_streams DESC
        LIMIT {limit}
    """).df()


def short_play_ratio(parquet_path: str | Path = DEFAULT_PARQUET, *,
                     min_streams: int = 50,
                     threshold: float = 0.7,
                     con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Users whose plays are overwhelmingly <30 seconds.

    Skip-spam bots boost play counts by triggering the stream-counting
    threshold then bailing. ``min_streams`` filters out low-volume users where
    the ratio is statistically noisy.
    """
    con = _connect(parquet_path, con)
    return con.execute(f"""
        SELECT
            user_id,
            COUNT(*) AS total_streams,
            SUM(CASE WHEN play_duration_sec < 30 THEN 1 ELSE 0 END) * 1.0 /
                COUNT(*) AS short_play_ratio,
            AVG(play_duration_sec) AS avg_play_duration_sec
        FROM streams
        GROUP BY user_id
        HAVING COUNT(*) >= {min_streams}
           AND short_play_ratio >= {threshold}
        ORDER BY short_play_ratio DESC, total_streams DESC
    """).df()


def geo_anomalies(parquet_path: str | Path = DEFAULT_PARQUET, *,
                  min_countries: int = 5,
                  con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Users streaming from N+ countries within a single 1-hour window.

    Captures impossible-travel signatures used by account-sharing rings and
    proxy-driven streaming bots.
    """
    con = _connect(parquet_path, con)
    return con.execute(f"""
        WITH hourly AS (
            SELECT
                user_id,
                DATE_TRUNC('hour', timestamp) AS hour_bucket,
                COUNT(DISTINCT country) AS country_count,
                LIST(DISTINCT country) AS countries
            FROM streams
            GROUP BY user_id, hour_bucket
        )
        SELECT *
        FROM hourly
        WHERE country_count >= {min_countries}
        ORDER BY country_count DESC, user_id
    """).df()


def repeat_offenders(parquet_path: str | Path = DEFAULT_PARQUET, *,
                     min_plays: int = 100,
                     con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """(user, track) pairs where the same user looped the same track N+ times.

    Direct signal for loop-bot accounts boosting a specific track's stream
    count.
    """
    con = _connect(parquet_path, con)
    return con.execute(f"""
        SELECT
            user_id,
            track_id,
            artist_id,
            COUNT(*) AS plays,
            MIN(timestamp) AS first_play,
            MAX(timestamp) AS last_play
        FROM streams
        GROUP BY user_id, track_id, artist_id
        HAVING COUNT(*) >= {min_plays}
        ORDER BY plays DESC
    """).df()


def coordinated_clusters(parquet_path: str | Path = DEFAULT_PARQUET, *,
                         window_minutes: int = 5,
                         min_users: int = 20,
                         con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Groups of users streaming the same artist within a tight time window
    from the same /24 IP subnet — the coordinated-farm signature.

    Returns one row per (artist, subnet, time-window) cluster, with the count
    of distinct users in that cluster.
    """
    con = _connect(parquet_path, con)
    # window_minutes baked into DATE_TRUNC requires the 'minute' bucket then
    # FLOOR by the window size.
    return con.execute(f"""
        WITH bucketed AS (
            SELECT
                artist_id,
                SUBSTR(ip_address, 1, LENGTH(ip_address) - LENGTH(SPLIT_PART(ip_address, '.', 4)) - 1)
                    AS subnet,
                TIMESTAMP 'epoch' + INTERVAL '1 second' *
                    (CAST(EPOCH(timestamp) AS BIGINT) -
                     (CAST(EPOCH(timestamp) AS BIGINT) % ({window_minutes} * 60)))
                    AS window_start,
                user_id
            FROM streams
        )
        SELECT
            artist_id,
            subnet,
            window_start,
            COUNT(DISTINCT user_id) AS user_count,
            LIST(DISTINCT user_id) AS users
        FROM bucketed
        GROUP BY artist_id, subnet, window_start
        HAVING COUNT(DISTINCT user_id) >= {min_users}
        ORDER BY user_count DESC, window_start
    """).df()


INVESTIGATIONS = {
    "top_users_by_volume": top_users_by_volume,
    "short_play_ratio": short_play_ratio,
    "geo_anomalies": geo_anomalies,
    "repeat_offenders": repeat_offenders,
    "coordinated_clusters": coordinated_clusters,
}
