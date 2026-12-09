"""End-to-end SprayerPipeline before-vs-after evaluation across unseen grouped field seedlings."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.inference.pipeline import SprayerPipeline


def main() -> None:
    split_path = REPO / "data" / "field_collection" / "field_grouped_split.json"
    raw_dir = REPO / "data" / "field_collection" / "raw" / "dataset"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    test_names: list[str] = list(split["splits"]["field_test"])

    wx = {
        "source": "manual",
        "temperature_c": 24.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_kmh": 5.0,
        "current_rain_mm": 0.0,
        "forecast_max_rain_prob_pct": 10.0,
        "forecast_total_rain_mm": 0.0,
    }

    pipe = SprayerPipeline(repo_root=REPO)
    modes = [
        ("baseline_lab_only", False, False),
        ("adapted_standard", False, True),
        ("adapted_field_mode", True, True),
    ]

    summary: dict[str, dict] = {}
    for label, fmode, use_fa in modes:
        actions: Counter[str] = Counter()
        preds: Counter[str] = Counter()
        rel_cnt = 0
        pump_cnt = 0
        hsv_vals: list[float] = []
        confs: list[float] = []

        for name in test_names:
            raw_bytes = (raw_dir / name).read_bytes()
            res = pipe.run_bytes(
                raw_bytes,
                filename=name,
                weather_data=wx,
                field_mode=fmode,
                use_field_adapter=use_fa,
            )
            act = res.decision.action if res.decision else "None"
            actions[act] += 1
            if res.top_predictions:
                preds[res.top_predictions[0]["class_name"]] += 1
                confs.append(float(res.top_predictions[0]["probability"]))
            if res.reliability.get("reliable"):
                rel_cnt += 1
            if res.relay and res.relay.pump_on:
                pump_cnt += 1
            if res.severity is not None:
                hsv_vals.append(float(res.severity.affected_area_pct))

        n = len(test_names)
        healthy_acc = preds.get("Tomato___healthy", 0) / max(n, 1)
        summary[label] = {
            "n": n,
            "healthy_accuracy": round(healthy_acc, 4),
            "reliable_accept_rate": round(rel_cnt / max(n, 1), 4),
            "false_pump_triggers": pump_cnt,
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_hsv_affected_pct": round(float(np.mean(hsv_vals)), 2),
            "max_hsv_affected_pct": round(float(np.max(hsv_vals)), 2),
            "actions": dict(actions),
            "top_predictions": dict(preds),
        }

    out_path = REPO / "models" / "metadata" / "field_65_pipeline_eval.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
