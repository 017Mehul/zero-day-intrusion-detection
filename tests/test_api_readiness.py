from types import SimpleNamespace

from fastapi.testclient import TestClient

from deployment.api import dependencies
from deployment.api.main import app


def test_probes_and_prediction_unready_when_artifact_load_fails(monkeypatch):
    def unavailable():
        raise RuntimeError("private mount path")
    monkeypatch.setenv("SA_ZD_NIDS_API_KEY", "test-key")
    monkeypatch.setattr(dependencies, "ModelManager", unavailable)
    with TestClient(app) as client:
        assert client.get("/livez").json() == {"live": True}
        probe = client.get("/readyz")
        assert probe.status_code == 503
        assert "private mount path" not in probe.text
        assert client.get("/api/v1/ready", headers={"X-API-Key": "test-key"}).status_code == 503
        assert client.post("/api/v1/predict", json={"features": [0.0]}, headers={"X-API-Key": "test-key"}).status_code == 503


def test_ready_probe_recovers_on_restart_with_good_artifacts(monkeypatch):
    monkeypatch.setattr(dependencies, "ModelManager", lambda: SimpleNamespace(metadata={"version": 3}))
    with TestClient(app) as client:
        assert client.get("/readyz").json() == {"ready": True}
    assert dependencies._model_manager is None


def test_artifacts_are_immutable_by_default(monkeypatch):
    monkeypatch.delenv("SA_ZD_NIDS_ENABLE_SERVING_ADAPTATION", raising=False)
    manager = object.__new__(dependencies.ModelManager)
    assert manager.trigger_adaptation() == {"status": "disabled", "reason": "immutable_serving_artifacts"}


def test_dashboard_sends_configured_key_without_following_redirects(monkeypatch):
    from deployment.frontend import api_client

    calls = []

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(status_code=200)

    monkeypatch.setenv("SA_ZD_NIDS_API_URL", "http://api:8000/")
    monkeypatch.setenv("SA_ZD_NIDS_API_KEY", "test-key")
    monkeypatch.setattr(api_client.requests, "request", capture)
    assert api_client.request("get", "/health", timeout=3).status_code == 200
    assert calls == [
        (("get", "http://api:8000/api/v1/health"), {"headers": {"X-API-Key": "test-key"}, "allow_redirects": False, "timeout": 3})
    ]


def test_synthetic_artifacts_load_and_serve_prediction(tmp_path, monkeypatch):
    import json
    import joblib
    import numpy as np
    import torch
    import yaml

    from sa_zd_nids.models.autoencoder import AutoencoderNet
    from sa_zd_nids.models.classifier import KnownAttackClassifier

    config = {
        "project": {"random_state": 42},
        "classifier": {"model_type": "random_forest", "confidence_threshold": 0, "random_forest": {"n_estimators": 3}},
        "anomaly": {"hidden_dims": [4, 3, 2], "use_gpu": False},
        "drift": {"adwin_delta": 0.01},
    }
    inputs = np.asarray([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    labels = np.asarray(["BENIGN", "BENIGN", "EVENT", "EVENT"])
    classifier = KnownAttackClassifier(config)
    classifier.fit(inputs, labels, inputs, labels)
    joblib.dump(classifier, tmp_path / "classifier.joblib")
    torch.save(AutoencoderNet(2, [4, 3, 2]).state_dict(), tmp_path / "autoencoder.pt")
    (tmp_path / "metadata.json").write_text(json.dumps({"feature_names": ["f1", "f2"], "benign_label": "BENIGN"}))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("SA_ZD_NIDS_CONFIG", str(cfg))
    monkeypatch.setenv("SA_ZD_NIDS_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("SA_ZD_NIDS_API_KEY", "test-key")
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        reply = client.post("/api/v1/predict", json={"features": [-2.0, 0.0]}, headers={"X-API-Key": "test-key"})
        assert reply.status_code == 200, reply.text
        assert reply.json()["prediction"] == "BENIGN"
