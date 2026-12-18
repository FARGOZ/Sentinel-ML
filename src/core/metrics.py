"""Lightweight, zero-dependency Prometheus text-format metrics registry for Sentinel-ML."""

from __future__ import annotations

import threading
from collections import defaultdict


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class MetricsRegistry:
    """Thread-safe in-memory counters and latency accumulators exported in Prometheus 0.0.4 format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictions: dict[tuple[str, str], int] = defaultdict(int)
        self._alerts: dict[tuple[str, str, str], int] = defaultdict(int)
        self._models_trained: dict[tuple[str, str], int] = defaultdict(int)
        self._latency_sum: float = 0.0
        self._latency_count: int = 0

    def reset(self) -> None:
        with self._lock:
            self._predictions.clear()
            self._alerts.clear()
            self._models_trained.clear()
            self._latency_sum = 0.0
            self._latency_count = 0

    def record_prediction(self, asset_code: str, status: str, latency_seconds: float) -> None:
        with self._lock:
            self._predictions[(asset_code, status)] += 1
            self._latency_sum += max(0.0, float(latency_seconds))
            self._latency_count += 1

    def record_alert(self, asset_code: str, alert_type: str, severity: str) -> None:
        with self._lock:
            self._alerts[(asset_code, alert_type, severity)] += 1

    def record_training(self, asset_code: str, algorithm: str) -> None:
        with self._lock:
            self._models_trained[(asset_code, algorithm)] += 1

    def render_prometheus(
        self,
        db_assets: int = 0,
        db_alerts: int = 0,
        db_active_models: int = 0,
    ) -> str:
        """Render all counters and live DB gauges in Prometheus exposition format 0.0.4."""
        lines: list[str] = [
            "# HELP sentinel_predictions_total Total online/batch predictions processed by asset and status.",
            "# TYPE sentinel_predictions_total counter",
        ]
        with self._lock:
            for (asset, status), count in sorted(self._predictions.items()):
                lines.append(
                    f'sentinel_predictions_total{{asset_code="{_escape_label(asset)}",status="{_escape_label(status)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP sentinel_alerts_total Total alerts triggered by asset, alert_type, and severity.",
                    "# TYPE sentinel_alerts_total counter",
                ]
            )
            for (asset, atype, sev), count in sorted(self._alerts.items()):
                lines.append(
                    f'sentinel_alerts_total{{asset_code="{_escape_label(asset)}",alert_type="{_escape_label(atype)}",severity="{_escape_label(sev)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP sentinel_models_trained_total Total model training runs completed.",
                    "# TYPE sentinel_models_trained_total counter",
                ]
            )
            for (asset, algo), count in sorted(self._models_trained.items()):
                lines.append(
                    f'sentinel_models_trained_total{{asset_code="{_escape_label(asset)}",algorithm="{_escape_label(algo)}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP sentinel_prediction_latency_seconds Total and count of prediction inference latencies.",
                    "# TYPE sentinel_prediction_latency_seconds summary",
                    f"sentinel_prediction_latency_seconds_sum {self._latency_sum:.6f}",
                    f"sentinel_prediction_latency_seconds_count {self._latency_count}",
                ]
            )

        lines.extend(
            [
                "# HELP sentinel_db_assets_total Total monitored assets registered in SQL storage.",
                "# TYPE sentinel_db_assets_total gauge",
                f"sentinel_db_assets_total {int(db_assets)}",
                "# HELP sentinel_db_alerts_total Total historical alerts stored in SQL.",
                "# TYPE sentinel_db_alerts_total gauge",
                f"sentinel_db_alerts_total {int(db_alerts)}",
                "# HELP sentinel_db_active_models_total Total active promoted ML models in registry.",
                "# TYPE sentinel_db_active_models_total gauge",
                f"sentinel_db_active_models_total {int(db_active_models)}",
                "",
            ]
        )
        return "\n".join(lines)


metrics_registry = MetricsRegistry()
