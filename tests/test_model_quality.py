"""Quality gate: a retrained model that regresses below these floors fails CI."""

import json

from house_price import config
from house_price.data_loader import sha256_file
from tests.conftest import requires_model

pytestmark = requires_model


def _metrics():
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def test_r2_floor():
    assert _metrics()["test_metrics"]["r2_score"] >= 0.95


def test_mape_ceiling():
    assert _metrics()["test_metrics"]["mape_pct"] <= 8.0


def test_interval_is_calibrated():
    # Held-out coverage must be close to the nominal 90 %.
    iv = _metrics()["interval"]
    assert abs(iv["test_coverage"] - iv["nominal_coverage"]) <= 0.05


def test_metadata_matches_artifact():
    meta = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["artifact_sha256"] == sha256_file(config.MODEL_PATH)
