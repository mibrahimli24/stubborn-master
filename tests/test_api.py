import io
import uuid
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend import server


client = TestClient(server.app)


def audio_bytes(duration=1.0, sample_rate=22050):
    samples = np.zeros((int(duration * sample_rate), 2), dtype=np.float32)
    samples[:, 0] = 0.1
    samples[:, 1] = -0.1
    output = io.BytesIO()
    sf.write(output, samples, sample_rate, format="WAV")
    return output.getvalue()


def fake_master(input_path, output_path, **kwargs):
    audio, sample_rate = sf.read(input_path)
    sf.write(output_path, audio, sample_rate)
    return {"ratios": [1.0, 0.0, 0.0, 0.0]}


def fake_analysis(before_path, after_path):
    return {
        "before": {"loudness_lufs": -16.0, "peak_db": -10.0, "crest_factor": 4.0, "headroom_db": 10.0, "loudness_range_lu": 3.0},
        "after": {"loudness_lufs": -14.0, "peak_db": -1.0, "crest_factor": 3.5, "headroom_db": 1.0, "loudness_range_lu": 2.5},
        "compression": {"low_db": 0.5, "mid_db": 0.5, "high_db": 0.5},
    }


def patch_master(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(server, "run_production_master", fake_master)
    monkeypatch.setattr(server, "analyze_files", fake_analysis)
    monkeypatch.setattr(server, "add_history", lambda *args: None)
    monkeypatch.setattr(server, "increment_usage", lambda *args: None)
    monkeypatch.setattr(server, "get_usage", lambda *args: {"tracks_processed": 0})
    monkeypatch.setattr(server, "get_preset", lambda preset_id: None)


def test_health_styles_and_static_frontend():
    assert client.get("/health").status_code == 200
    assert len(client.get("/api/styles").json()["styles"]) >= 10
    page = client.get("/index.html")
    assert page.status_code == 200
    assert "AI mastering console" in page.text


def test_master_feedback_history_and_exports(monkeypatch, tmp_path):
    patch_master(monkeypatch, tmp_path)
    response = client.post("/api/master", files={"file": ("test.wav", audio_bytes(), "audio/wav")})
    assert response.status_code == 200
    payload = response.json()
    assert {"track_id", "orig", "mast", "analysis", "ratios"}.issubset(payload)

    feedback = client.post("/api/feedback", json={"track_id": payload["track_id"], "rating": 5, "comment": "clear"})
    assert feedback.status_code == 200
    assert client.get("/api/history").status_code == 200

    mastered_name = Path(payload["mast"]).name
    for format_name in ("wav24", "wav16", "flac", "mid-side"):
        export = client.get(f"/api/export/{mastered_name}?format={format_name}")
        assert export.status_code == 200, format_name


def test_batch_reference_style_vocal_loudness_and_mix(monkeypatch, tmp_path):
    patch_master(monkeypatch, tmp_path)
    first = ("one.wav", audio_bytes(), "audio/wav")
    second = ("two.wav", audio_bytes(), "audio/wav")
    batch = client.post("/api/master-batch", files=[("files", first), ("files", second)])
    assert batch.status_code == 200
    assert batch.json()["processed"] == 2

    reference = client.post("/api/master-to-reference", files={"reference": first, "user_track": second})
    assert reference.status_code == 200
    assert "reference" in reference.json()

    style = client.post("/api/master-in-style?style=ambient", files={"file": first})
    assert style.status_code == 200
    assert "file" in style.json()

    vocals = client.post("/api/enhance-vocals", files={"file": first})
    assert vocals.status_code == 200
    assert "diagnostics" in vocals.json()

    loudness = client.post("/api/loudness-check", files={"file": first})
    assert loudness.status_code == 200
    assert "warnings" in loudness.json()

    mix = client.post("/api/mix-assistant?labels=vocals,bass", files=[("files", first), ("files", second)])
    assert mix.status_code == 200
    assert len(mix.json()["advice"]) == 2


def test_auth_helpers_and_validation(monkeypatch):
    password_hash = server.hash_password("TestPassword123!")
    assert server.verify_password("TestPassword123!", password_hash)
    assert not server.verify_password("wrong", password_hash)
    assert client.post("/api/master", files={"file": ("bad.txt", b"bad", "text/plain")}).status_code == 415
    assert client.post("/api/feedback", json={"track_id": str(uuid.uuid4()), "rating": 6}).status_code == 400


def test_auth_subscription_checkout_and_remote(monkeypatch, tmp_path):
    email = f"release-{uuid.uuid4().hex}@example.test"
    password = "ReleaseTest123!"
    registered = client.post("/api/auth/register", json={"email": email, "password": password})
    assert registered.status_code == 200
    token = registered.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/auth/login", json={"email": email, "password": password}).status_code == 200
    assert client.get("/api/account", headers=headers).status_code == 200
    assert client.post("/api/subscription/activate?tier=pro", headers=headers).status_code == 200

    monkeypatch.setattr(server, "run_production_master", fake_master)
    monkeypatch.setattr(server, "UPLOAD_DIR", str(tmp_path))
    remote = client.post("/api/master-remote", headers=headers, files={"file": ("remote.wav", audio_bytes(), "audio/wav")})
    assert remote.status_code == 200
    assert client.post("/api/create-checkout?tier=pro", headers=headers).status_code in (501, 503)

    with server.connect() as connection:
        connection.execute("DELETE FROM users WHERE email = ?", (email,))
