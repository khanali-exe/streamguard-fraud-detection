"""Synthetic streaming event generator for StreamGuard.

Produces ~100k events across 5,000 users, 2,000 tracks, and 500 artists over
30 days. Most users are legitimate; ~5% are fraud accounts that exhibit one of
four abuse patterns. The ``is_fraud`` column is held aside as ground truth and
is NOT consumed by any detector.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED = 42
N_USERS = 5_000
N_TRACKS = 2_000
N_ARTISTS = 500
N_LEGIT_EVENTS_TARGET = 100_000
DAYS = 30

COUNTRIES = [
    "US", "GB", "DE", "FR", "ES", "IT", "BR", "MX", "CA", "AU",
    "JP", "KR", "IN", "NL", "SE", "NO", "PL", "AR", "ZA", "NG",
]
DEVICES = ["mobile", "desktop", "web"]
DEVICE_WEIGHTS = [0.6, 0.25, 0.15]


def _random_ip(rng: random.Random) -> str:
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def _ip_in_subnet(rng: random.Random, subnet_prefix: str) -> str:
    return f"{subnet_prefix}.{rng.randint(1, 254)}"


def _build_catalog(rng: random.Random) -> tuple[list[str], list[str], dict[str, str], dict[str, int]]:
    artists = [f"artist_{i:04d}" for i in range(N_ARTISTS)]
    tracks = [f"track_{i:05d}" for i in range(N_TRACKS)]
    track_to_artist = {t: rng.choice(artists) for t in tracks}
    track_length = {t: rng.randint(120, 360) for t in tracks}
    return artists, tracks, track_to_artist, track_length


def _legit_events(
    rng: random.Random,
    user_ids: list[str],
    tracks: list[str],
    track_to_artist: dict[str, str],
    track_length: dict[str, int],
    start: datetime,
) -> list[dict]:
    events: list[dict] = []
    target_per_user = N_LEGIT_EVENTS_TARGET // len(user_ids)
    for uid in user_ids:
        country = rng.choice(COUNTRIES)
        ip = _random_ip(rng)
        device = rng.choices(DEVICES, weights=DEVICE_WEIGHTS, k=1)[0]
        # 5-50 streams/day on average across the 30-day window
        n_events = max(5, int(rng.gauss(target_per_user, target_per_user * 0.3)))
        for _ in range(n_events):
            track = rng.choice(tracks)
            length = track_length[track]
            # play 60-100% of track typically, occasional skip
            if rng.random() < 0.1:
                play = rng.randint(5, 45)
            else:
                play = int(length * rng.uniform(0.5, 1.0))
            ts = start + timedelta(
                days=rng.randint(0, DAYS - 1),
                seconds=rng.randint(0, 86_399),
            )
            events.append({
                "event_id": str(uuid.uuid4()),
                "user_id": uid,
                "track_id": track,
                "artist_id": track_to_artist[track],
                "timestamp": ts,
                "play_duration_sec": min(play, length),
                "track_length_sec": length,
                "country": country,
                "device_type": device,
                "ip_address": ip,
                "is_fraud": 0,
                "fraud_type": "none",
            })
    return events


def _skip_spam_user(rng: random.Random, uid: str, tracks: list[str],
                    track_to_artist: dict[str, str], track_length: dict[str, int],
                    start: datetime) -> list[dict]:
    """500+ plays/day, almost all <30 seconds. Bursty: active on a few days only."""
    events = []
    country = rng.choice(COUNTRIES)
    ip = _random_ip(rng)
    active_days = rng.sample(range(DAYS), k=rng.randint(2, 5))
    for day in active_days:
        n = rng.randint(500, 750)
        for _ in range(n):
            track = rng.choice(tracks)
            ts = start + timedelta(days=day, seconds=rng.randint(0, 86_399))
            play = rng.randint(3, 28)
            events.append({
                "event_id": str(uuid.uuid4()),
                "user_id": uid,
                "track_id": track,
                "artist_id": track_to_artist[track],
                "timestamp": ts,
                "play_duration_sec": play,
                "track_length_sec": track_length[track],
                "country": country,
                "device_type": "mobile",
                "ip_address": ip,
                "is_fraud": 1,
                "fraud_type": "skip_spam",
            })
    return events


def _loop_bot_user(rng: random.Random, uid: str, tracks: list[str],
                   track_to_artist: dict[str, str], track_length: dict[str, int],
                   start: datetime) -> list[dict]:
    """Same track 100+ times by single user."""
    events = []
    country = rng.choice(COUNTRIES)
    ip = _random_ip(rng)
    target_track = rng.choice(tracks)
    n_loops = rng.randint(150, 400)
    base_ts = start + timedelta(days=rng.randint(0, DAYS - 1))
    for i in range(n_loops):
        ts = base_ts + timedelta(seconds=i * rng.randint(30, 120))
        events.append({
            "event_id": str(uuid.uuid4()),
            "user_id": uid,
            "track_id": target_track,
            "artist_id": track_to_artist[target_track],
            "timestamp": ts,
            "play_duration_sec": rng.randint(45, track_length[target_track]),
            "track_length_sec": track_length[target_track],
            "country": country,
            "device_type": rng.choice(DEVICES),
            "ip_address": ip,
            "is_fraud": 1,
            "fraud_type": "loop_bot",
        })
    return events


def _geo_hopper_user(rng: random.Random, uid: str, tracks: list[str],
                     track_to_artist: dict[str, str], track_length: dict[str, int],
                     start: datetime) -> list[dict]:
    """5+ countries within 1 hour."""
    events = []
    n_bursts = rng.randint(2, 5)
    for _ in range(n_bursts):
        burst_start = start + timedelta(
            days=rng.randint(0, DAYS - 1),
            seconds=rng.randint(0, 80_000),
        )
        countries = rng.sample(COUNTRIES, k=rng.randint(5, 9))
        for i, c in enumerate(countries):
            track = rng.choice(tracks)
            ts = burst_start + timedelta(minutes=i * rng.randint(3, 11))
            events.append({
                "event_id": str(uuid.uuid4()),
                "user_id": uid,
                "track_id": track,
                "artist_id": track_to_artist[track],
                "timestamp": ts,
                "play_duration_sec": rng.randint(60, 240),
                "track_length_sec": track_length[track],
                "country": c,
                "device_type": rng.choice(DEVICES),
                "ip_address": _random_ip(rng),
                "is_fraud": 1,
                "fraud_type": "geo_hopper",
            })
    # also a baseline of normal-looking activity so the user isn't a pure outlier on volume
    country = rng.choice(COUNTRIES)
    ip = _random_ip(rng)
    for _ in range(rng.randint(20, 60)):
        track = rng.choice(tracks)
        ts = start + timedelta(days=rng.randint(0, DAYS - 1), seconds=rng.randint(0, 86_399))
        events.append({
            "event_id": str(uuid.uuid4()),
            "user_id": uid,
            "track_id": track,
            "artist_id": track_to_artist[track],
            "timestamp": ts,
            "play_duration_sec": rng.randint(60, 240),
            "track_length_sec": track_length[track],
            "country": country,
            "device_type": "mobile",
            "ip_address": ip,
            "is_fraud": 1,
            "fraud_type": "geo_hopper",
        })
    return events


def _coordinated_farm(rng: random.Random, farm_uids: list[str], artists: list[str],
                      tracks: list[str], track_to_artist: dict[str, str],
                      track_length: dict[str, int], start: datetime) -> list[dict]:
    """50+ accounts streaming same artist within minutes, from same /24 subnet."""
    events = []
    subnet_prefix = ".".join(str(rng.randint(1, 254)) for _ in range(3))
    target_artist = rng.choice(artists)
    artist_tracks = [t for t, a in track_to_artist.items() if a == target_artist]
    if not artist_tracks:
        artist_tracks = [rng.choice(tracks)]
    country = rng.choice(COUNTRIES)
    n_bursts = rng.randint(4, 8)
    for _ in range(n_bursts):
        burst_start = start + timedelta(
            days=rng.randint(0, DAYS - 1),
            seconds=rng.randint(0, 80_000),
        )
        for uid in farm_uids:
            track = rng.choice(artist_tracks)
            ts = burst_start + timedelta(seconds=rng.randint(0, 240))
            events.append({
                "event_id": str(uuid.uuid4()),
                "user_id": uid,
                "track_id": track,
                "artist_id": target_artist,
                "timestamp": ts,
                "play_duration_sec": rng.randint(45, track_length[track]),
                "track_length_sec": track_length[track],
                "country": country,
                "device_type": rng.choice(DEVICES),
                "ip_address": _ip_in_subnet(rng, subnet_prefix),
                "is_fraud": 1,
                "fraud_type": "coordinated_farm",
            })
    return events


def generate(output_path: str | Path = "data/streams.parquet", seed: int = RNG_SEED) -> pd.DataFrame:
    """Generate the full event dataset and write it to parquet.

    Returns the DataFrame for convenience.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    start = datetime(2026, 4, 24)  # 30 days ending ~today
    artists, tracks, track_to_artist, track_length = _build_catalog(rng)

    # 5% fraud: split across the 4 patterns
    n_fraud_users = int(N_USERS * 0.05)
    n_skip = int(n_fraud_users * 0.20)
    n_loop = int(n_fraud_users * 0.20)
    n_geo = int(n_fraud_users * 0.20)
    n_farm = n_fraud_users - n_skip - n_loop - n_geo  # remainder (~40%) → at least one farm

    all_uids = [f"user_{i:05d}" for i in range(N_USERS)]
    rng.shuffle(all_uids)
    skip_uids = all_uids[:n_skip]
    loop_uids = all_uids[n_skip:n_skip + n_loop]
    geo_uids = all_uids[n_skip + n_loop:n_skip + n_loop + n_geo]
    farm_uids = all_uids[n_skip + n_loop + n_geo:n_skip + n_loop + n_geo + n_farm]
    legit_uids = all_uids[n_fraud_users:]

    events: list[dict] = []

    # Legitimate users
    events.extend(_legit_events(rng, legit_uids, tracks, track_to_artist, track_length, start))

    # Fraud cohorts
    for uid in skip_uids:
        events.extend(_skip_spam_user(rng, uid, tracks, track_to_artist, track_length, start))
    for uid in loop_uids:
        events.extend(_loop_bot_user(rng, uid, tracks, track_to_artist, track_length, start))
    for uid in geo_uids:
        events.extend(_geo_hopper_user(rng, uid, tracks, track_to_artist, track_length, start))

    # Coordinated farm: split farm_uids into one or more clusters of 50+
    cluster_size = 55
    clusters = []
    for i in range(0, len(farm_uids), cluster_size):
        cluster = farm_uids[i:i + cluster_size]
        if len(cluster) < 50:
            if clusters:
                clusters[-1].extend(cluster)
            continue
        clusters.append(list(cluster))
    for cluster in clusters:
        events.extend(_coordinated_farm(rng, cluster, artists, tracks,
                                        track_to_artist, track_length, start))

    df = pd.DataFrame(events)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Wrote {len(df):,} events to {out}")
    print(f"  Users:        {df['user_id'].nunique():,}")
    print(f"  Fraud users:  {df.loc[df['is_fraud'] == 1, 'user_id'].nunique():,}")
    print(f"  Tracks:       {df['track_id'].nunique():,}")
    print(f"  Artists:      {df['artist_id'].nunique():,}")
    print(f"  Date range:   {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print("  Fraud breakdown:")
    print(df[df["is_fraud"] == 1].groupby("fraud_type")["user_id"].nunique().to_string())
    return df


if __name__ == "__main__":
    generate()
