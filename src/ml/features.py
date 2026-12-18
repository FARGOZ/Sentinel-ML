"""Time-based rolling window feature engineering shared identically by training and online inference."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from src.core.config import AssetConfig


def _segment_by_gaps(timestamps: pd.Series, max_gap_minutes: int) -> pd.Series:
    """Assign a monotonically increasing segment ID whenever a time gap exceeds max_gap_minutes."""
    deltas = timestamps.diff()
    new_segment = deltas > timedelta(minutes=int(max_gap_minutes))
    return new_segment.cumsum()


def _compute_segment_features(seg_df: pd.DataFrame, config: AssetConfig) -> pd.DataFrame:
    """Compute time-indexed rolling statistics, deltas, and hourly drift slopes for one contiguous segment."""
    indexed = seg_df.set_index("timestamp").sort_index()
    short_win = f"{config.features.short_window_minutes}min"
    long_win = f"{config.features.long_window_minutes}min" if config.features.long_window_minutes else None
    min_samples = config.features.min_samples_in_window

    feature_cols: dict[str, pd.Series] = {}

    # Sample count within the short rolling window (used to enforce WARMING_UP)
    first_sensor = config.sensor_names[0]
    window_counts = indexed[first_sensor].rolling(short_win, min_periods=1).count()

    # Elapsed hours inside this segment for physical drift slope (units per hour)
    t_hours = (indexed.index - indexed.index[0]).total_seconds().to_numpy() / 3600.0
    short_win_hours = config.features.short_window_minutes / 60.0

    for sensor in config.sensor_names:
        s = indexed[sensor].astype(float)
        roll_short = s.rolling(short_win, min_periods=min_samples)

        short_mean = roll_short.mean()
        short_std = roll_short.std().fillna(0.0)
        short_min = roll_short.min()
        short_max = roll_short.max()
        delta = s.diff().fillna(0.0)

        # Physical drift slope (units/hour) over the short window using start-to-end linear rate
        # Vectorized via rolling first value and elapsed time within the window
        values = s.to_numpy(dtype=float)
        slopes = np.full(len(values), np.nan, dtype=float)
        left = 0
        for right in range(len(values)):
            while t_hours[right] - t_hours[left] > short_win_hours and left < right:
                left += 1
            count = right - left + 1
            if count >= min_samples:
                dt = t_hours[right] - t_hours[left]
                if dt > 1e-6:
                    # Ordinary least-squares slope over the window
                    x = t_hours[left : right + 1]
                    y = values[left : right + 1]
                    x_centered = x - x.mean()
                    denom = float(np.dot(x_centered, x_centered))
                    slopes[right] = float(np.dot(x_centered, y - y.mean()) / denom) if denom > 1e-12 else 0.0
                else:
                    slopes[right] = 0.0

        feature_cols[f"{sensor}__raw"] = s
        feature_cols[f"{sensor}__short_mean"] = short_mean
        feature_cols[f"{sensor}__short_std"] = short_std
        feature_cols[f"{sensor}__short_min"] = short_min
        feature_cols[f"{sensor}__short_max"] = short_max
        feature_cols[f"{sensor}__delta"] = delta
        feature_cols[f"{sensor}__short_slope"] = pd.Series(slopes, index=indexed.index)

        if long_win is not None:
            long_mean = s.rolling(long_win, min_periods=min_samples).mean()
            feature_cols[f"{sensor}__long_mean"] = long_mean
            feature_cols[f"{sensor}__long_diff"] = short_mean - long_mean

    feat_df = pd.DataFrame(feature_cols, index=indexed.index)
    feat_df["__window_ready"] = window_counts >= min_samples
    feat_df["timestamp"] = indexed.index
    if "true_label" in indexed.columns:
        feat_df["true_label"] = indexed["true_label"].to_numpy()
    return feat_df.reset_index(drop=True)


def build_features(
    df: pd.DataFrame,
    config: AssetConfig,
    drop_unready: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build time-based rolling features identically for offline training and online inference.

    Returns:
        (features_df, feature_column_names)
    """
    if df.empty:
        return pd.DataFrame(), []

    work = df.sort_values("timestamp").reset_index(drop=True)
    segments = _segment_by_gaps(work["timestamp"], config.sampling.max_gap_minutes)

    parts = [
        _compute_segment_features(group, config)
        for _, group in work.groupby(segments, sort=True)
    ]
    combined = pd.concat(parts, ignore_index=True)

    meta_cols = {"timestamp", "true_label", "__window_ready"}
    feature_names = [c for c in combined.columns if c not in meta_cols]

    if drop_unready:
        combined = combined.loc[combined["__window_ready"]].dropna(subset=feature_names).reset_index(drop=True)

    return combined, feature_names


def feature_to_sensor_name(feature_name: str) -> str:
    """Extract the originating sensor name from a generated feature column."""
    return feature_name.split("__", 1)[0]
