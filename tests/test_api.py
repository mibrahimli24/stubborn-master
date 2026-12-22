"""US-1, US-3, US-8 and US-9 through the HTTP API. Only the classifier's opinion is stubbed."""
import io
import uuid
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np
import pyloudnorm
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend import database, server
from engine.genres import GENRE_IDS
from engine.measure import measure
from engine.predict import ModelUnavailable
from engine.profiles import build_profile
from tests.signals import song

RATE = 48000


def wav(audio, name="my song.wav"):
    buffer = io.BytesIO()
    sf.write(buffer, audio, RATE, format="WAV", subtype="PCM_24")
    return (name, buffer.getvalue(), "audio/wav")


@pytest.fixture(scope="session")
def mix():
    return wav(song(lufs=-24.0, seconds=11, seed=1, drive=1.0))


@pytest.fixture(scope="session")
def profiles():
    def make(tilt, lufs):
        return build_profile([measure(song(lufs=lufs, seconds=11, tilt=tilt, drive=1.5), RATE)] * 50, "test")
    base, metal = make(1.2, -14.0), make(0.8, -12.0)
    return {genre: metal if genre == "metal" else base for genre in GENRE_IDS}


class Opinion:
    """Stands in for the trained model."""
    metrics = {"top3_accuracy": 0.75}

    def suggest(self, audio, rate):
        return [{"genre": "rock", "confidence": 0.99}, {"genre": "metal", "confidence": 0.006},
                {"genre": "punk", "confidence": 0.003}, {"genre": "pop", "confidence": 0.001}]


@pytest.fixture
def opinion():
    return Opinion()


@pytest.fixture
def client(tmp_path, monkeypatch, opinion, profiles):
    monkeypatch.setattr(server, "STORAGE", tmp_path)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(server, "released_suggester", lambda: opinion)
    monkeypatch.setattr(server, "released_profiles", lambda: profiles)
    with TestClient(server.app) as test_client:
        yield test_client


def analyze(client, file):
    response = client.post("/api/analyze", files={"file": file})
    assert response.status_code == 200, response.text
    return response.json()


def test_upload_to_download(client, mix, profiles):
    song_info = analyze(client, mix)
    assert [s["genre"] for s in song_info["suggestions"]] == ["rock", "metal", "punk"]
    assert song_info["before"]["loudness"] == pytest.approx(-24.0, abs=0.1)
    response = client.post("/api/master", json={"track_id": song_info["track_id"], "genre": "rock"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["detected_genre"] == result["selected_genre"] == "rock"
    assert result["profile"]["loudness"]["median"] == profiles["rock"]["loudness"]["median"]

    download = client.get(result["master_url"])
    audio, rate = sf.read(io.BytesIO(download.content))
    source, _ = sf.read(io.BytesIO(mix[1]))
    assert rate == RATE and audio.shape == source.shape
    assert pyloudnorm.Meter(RATE).integrated_loudness(audio) == pytest.approx(result["target_loudness"], abs=0.5)
    assert "my song - master.wav" in unquote(download.headers["content-disposition"])
    original, _ = sf.read(io.BytesIO(client.get(result["original_url"]).content))
    np.testing.assert_allclose(original, source, atol=1e-6)

    history = client.get("/api/history").json()["history"]
    assert [(h["filename"], h["selected_genre"]) for h in history] == [("my song.wav", "rock")]


def test_override_is_used_and_recorded(client, mix, profiles):
    track = analyze(client, mix)["track_id"]
    result = client.post("/api/master", json={"track_id": track, "genre": "metal"}).json()
    assert (result["detected_genre"], result["selected_genre"]) == ("rock", "metal")
    assert result["target_loudness"] == profiles["metal"]["loudness"]["median"] != profiles["rock"]["loudness"]["median"]


def test_even_a_sure_suggestion_waits_for_a_person_to_choose(client, mix):
    track = analyze(client, mix)["track_id"]
    response = client.post("/api/master", json={"track_id": track})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "choose_genre"
    assert [t["genre"] for t in response.json()["detail"]["top"]] == ["rock", "metal", "punk"]
    assert client.get(f"/api/tracks/{track}/master").status_code == 404
    assert client.post("/api/master", json={"track_id": track, "genre": "rock"}).status_code == 200


def test_unsupported_genre_lists_the_supported_ones(client, mix):
    track = analyze(client, mix)["track_id"]
    response = client.post("/api/master", json={"track_id": track, "genre": "polka"})
    assert response.status_code == 400
    assert all(genre in response.json()["detail"]["message"] for genre in GENRE_IDS)


def test_batch_without_a_genre_masters_nothing(client, mix, tmp_path):
    response = client.post("/api/master-batch", files=[("files", mix)])
    assert response.status_code == 409 and response.json()["detail"]["code"] == "choose_genre"
    assert not (tmp_path / "tracks").exists()


def test_accuracy_is_reported(client):
    assert client.get("/health").json()["accuracy"]["top3_accuracy"] == 0.75


def test_already_mastered_needs_confirmation(client):
    track = analyze(client, wav(song(lufs=-10.0, seconds=11, drive=2.0)))["track_id"]
    response = client.post("/api/master", json={"track_id": track, "genre": "rock"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "already_mastered"
    assert client.get(f"/api/tracks/{track}/master").status_code == 404
    assert client.post("/api/master", json={"track_id": track, "genre": "rock", "confirm_mastered": True}).status_code == 200


def test_streaming_option_and_invalid_option(client, mix):
    track = analyze(client, mix)["track_id"]
    assert client.post("/api/master", json={"track_id": track, "genre": "rock", "loudness": "streaming"}).json()["target_loudness"] == -14.0
    assert client.post("/api/master", json={"track_id": track, "genre": "rock", "loudness": "max"}).status_code == 422


def test_no_model_means_unavailable_and_no_files(client, mix, monkeypatch, tmp_path):
    def missing():
        raise ModelUnavailable("No genre model has been released yet.")
    monkeypatch.setattr(server, "released_suggester", missing)
    for path, files in (("/api/analyze", {"file": mix}), ("/api/master-batch", [("files", mix)])):
        response = client.post(path, files=files)
        assert response.status_code == 503 and response.json()["detail"]["code"] == "model_unavailable"
    assert client.post("/api/master", json={"track_id": str(uuid.uuid4())}).status_code == 503
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("test.db")]
    assert client.get("/health").json()["model_available"] is False


@pytest.mark.parametrize("name", ["notes.txt", "song", "song.wav.exe"])
def test_unsupported_extension_stores_nothing(client, name, tmp_path):
    assert client.post("/api/analyze", files={"file": (name, b"data", "audio/wav")}).status_code == 415
    assert not (tmp_path / "tracks").exists() or not list((tmp_path / "tracks").iterdir())


def test_upload_limit_boundary(client, monkeypatch, mix, tmp_path):
    size = len(mix[1])
    for limit, status in ((size, 200), (size + 1, 200), (size - 1, 413)):
        monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", limit)
        before = set((tmp_path / "tracks").iterdir()) if (tmp_path / "tracks").exists() else set()
        assert client.post("/api/analyze", files={"file": mix}).status_code == status
        if status == 413:
            assert set((tmp_path / "tracks").iterdir()) == before
    assert 250 * 1024 * 1024 == server.DEFAULT_UPLOAD_LIMIT


@pytest.mark.parametrize("content,words", [(b"not audio", "decode"), (wav(np.zeros((RATE * 12, 2)))[1], "silent"), (b"", "decode")])
def test_unusable_audio_is_explained_and_removed(client, content, words, tmp_path):
    response = client.post("/api/analyze", files={"file": ("a.wav", content, "audio/wav")})
    assert response.status_code == 400 and words in response.json()["detail"]["message"]
    assert not list((tmp_path / "tracks").iterdir())


def test_same_filename_does_not_collide(client, mix):
    first = analyze(client, mix)
    second = analyze(client, wav(song(lufs=-30.0, seconds=11, seed=2), "my song.wav"))
    assert first["track_id"] != second["track_id"]
    kept, _ = sf.read(io.BytesIO(client.get(first["original_url"]).content))
    assert pyloudnorm.Meter(RATE).integrated_loudness(kept) == pytest.approx(-24.0, abs=0.1)


def test_batch_masters_good_songs_and_reports_the_rest(client, mix):
    loud = wav(song(lufs=-9.0, seconds=11, drive=2.0), "loud.wav")
    response = client.post("/api/master-batch?genre=metal", files=[("files", mix), ("files", loud), ("files", ("bad.wav", b"x", "audio/wav")), ("files", mix)])
    assert response.status_code == 200, response.text
    body = response.json()
    assert [r["status"] for r in body["results"]] == ["mastered", "already_mastered", "invalid", "mastered"]
    assert body["results"][0]["selected_genre"] == "metal"
    names = ZipFile(io.BytesIO(client.get(body["download_url"]).content)).namelist()
    assert names == ["my song - master.wav", "my song - master (2).wav"]


@pytest.mark.parametrize("count,status", [(10, 503), (11, 400)])
def test_batch_size_boundary(client, monkeypatch, count, status):
    def stop():
        raise ModelUnavailable("stop")
    monkeypatch.setattr(server, "released_suggester", stop)  # 10 passes the size check and reaches the model
    assert client.post("/api/master-batch", files=[("files", ("a.wav", b"x", "audio/wav"))] * count).status_code == status


def test_reference_matching(client, mix):
    reference = wav(song(lufs=-15.0, seconds=11, seed=5, tilt=0.9, drive=2.0), "reference.wav")
    response = client.post("/api/match-reference", files={"reference": reference, "file": mix})
    assert response.status_code == 200, response.text
    audio, _ = sf.read(io.BytesIO(client.get(response.json()["master_url"]).content))
    assert pyloudnorm.Meter(RATE).integrated_loudness(audio) == pytest.approx(-15.0, abs=0.5)


def test_exports(client, mix):
    result = client.post("/api/master", json={"track_id": analyze(client, mix)["track_id"], "genre": "rock"}).json()
    master, _ = sf.read(io.BytesIO(client.get(result["master_url"]).content))
    for name, container, subtype in (("wav24", "WAV", "PCM_24"), ("wav16", "WAV", "PCM_16"), ("flac", "FLAC", "PCM_24")):
        content = io.BytesIO(client.get(f"{result['master_url']}?format={name}").content)
        info = sf.info(content)
        assert (info.format, info.subtype) == (container, subtype)
        content.seek(0)
        np.testing.assert_allclose(sf.read(content)[0], master, atol=1e-4)
    side = sf.read(io.BytesIO(client.get(f"{result['master_url']}?format=mid-side").content))[0]
    np.testing.assert_allclose(side[:, 1], (master[:, 0] - master[:, 1]) / 2, atol=1e-6)
    assert client.get(f"{result['master_url']}?format=mp3").status_code == 400


def test_feedback_boundaries(client):
    for rating, status in ((0, 422), (1, 200), (5, 200), (6, 422)):
        assert client.post("/api/feedback", json={"track_id": str(uuid.uuid4()), "rating": rating}).status_code == status


@pytest.mark.parametrize("method,path", [
    ("post", "/api/auth/register"), ("post", "/api/auth/login"), ("get", "/api/account"),
    ("post", "/api/subscription/activate"), ("post", "/api/create-checkout"), ("get", "/api/admin/stats"),
    ("get", "/api/admin/users"), ("post", "/api/master-remote"), ("get", "/api/styles"), ("post", "/api/master-in-style"),
    ("get", "/api/presets"), ("post", "/api/presets"), ("post", "/api/enhance-vocals"), ("post", "/api/loudness-check"),
    ("post", "/api/mix-assistant"), ("get", "/admin.html")])
def test_removed_features_are_gone(client, method, path):
    assert getattr(client, method)(path).status_code == 404


@pytest.mark.parametrize("path", ["/.env.example", "/web_storage/app.db", "/backend/server.py", "/requirements.txt",
                                  "/..%2f.env.example", "/%2e%2e/requirements.txt", "/api/tracks/..%2f..%2fapp.db/original"])
def test_project_files_are_not_served(client, path):
    assert client.get(path).status_code in (404, 422)


def test_site_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Stubborn Master" in page.text
