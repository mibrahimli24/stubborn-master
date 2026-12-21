"""HTTP API and static site for Stubborn Master."""
import json
import os
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zipfile import ZIP_STORED, ZipFile

import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import database
from backend.exports import FORMATS, export
from engine.audio import AudioError, load_audio
from engine.genres import GENRES, require_genre
from engine.mastering import AlreadyMastered, master
from engine.measure import measure
from engine.predict import MODELS, ModelUnavailable, released_predictor
from engine.profiles import load_profiles, profile_from_reference

ROOT = Path(__file__).resolve().parent.parent
STORAGE = ROOT / "web_storage"
EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff", ".aif"}
DEFAULT_UPLOAD_LIMIT = 250 * 1024 * 1024
MAX_UPLOAD_BYTES = DEFAULT_UPLOAD_LIMIT
MAX_BATCH = 10
working = threading.Lock()  # each job holds a whole song in memory, so jobs run one at a time


@asynccontextmanager
async def lifespan(_app):
    database.initialize()
    yield


app = FastAPI(title="Stubborn Master API", version="2.0.0", lifespan=lifespan)


class Refusal(Exception):
    def __init__(self, status, code, message, **extra):
        self.status, self.detail = status, {"code": code, "message": message, **extra}


@app.exception_handler(Refusal)
async def show_refusal(_request: Request, refusal: Refusal):
    return JSONResponse({"detail": refusal.detail}, refusal.status)


@app.exception_handler(ModelUnavailable)
async def show_unavailable(_request: Request, error: ModelUnavailable):
    return JSONResponse({"detail": {"code": "model_unavailable", "message": str(error)}}, 503)


@lru_cache(maxsize=1)
def released_profiles():
    return load_profiles(MODELS / "genre_profiles.json")


# --- storage ---------------------------------------------------------------

def display_name(upload):
    return Path((upload.filename or "").replace("\\", "/")).name[:150]


def store_upload(upload, folder, stem):
    """Save an upload inside `folder`, enforcing type and size."""
    extension = Path(display_name(upload)).suffix.lower()
    if extension not in EXTENSIONS:
        raise Refusal(415, "unsupported_type", f"Unsupported file type. Upload one of: {', '.join(sorted(EXTENSIONS))}")
    folder.mkdir(parents=True, exist_ok=True)
    path, total = folder / f"{stem}{extension}", 0
    with open(path, "wb") as output:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise Refusal(413, "too_large", f"The file is larger than {MAX_UPLOAD_BYTES // 1024 ** 2} MB.")
            output.write(chunk)
    return path


def write_wav(path, audio, rate):
    temporary = path.with_suffix(".part")
    sf.write(str(temporary), audio, rate, format="WAV", subtype="PCM_24")
    os.replace(temporary, path)


def track_folder(track_id):
    return STORAGE / "tracks" / str(track_id)


def read_track(track_id):
    try:
        return json.loads((track_folder(track_id) / "track.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refusal(404, "unknown_track", "That song is no longer stored. Upload it again.") from None


# --- the workflow ----------------------------------------------------------

def add_track(upload, classify=True):
    """Store and analyse one upload. A song that is refused leaves nothing behind."""
    track_id = str(uuid.uuid4())
    folder = track_folder(track_id)
    try:
        source = store_upload(upload, folder, "upload")
        with working:
            try:
                audio, rate = load_audio(source)
            except AudioError as error:
                raise Refusal(400, "unusable_audio", str(error)) from error
            track = {"track_id": track_id, "filename": display_name(upload), "before": measure(audio, rate), "detected": None}
            if classify:
                prediction = released_predictor().predict(audio, rate)
                track["detected"] = {key: prediction[key] for key in ("genre", "confident", "top")}
            write_wav(folder / "original.wav", audio, rate)
        source.unlink()
        (folder / "track.json").write_text(json.dumps(track), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {**track, "original_url": f"/api/tracks/{track_id}/original"}


def choose_genre(track, requested):
    if requested != "auto":
        try:
            return require_genre(requested)
        except ValueError as error:
            raise Refusal(400, "unsupported_genre", str(error)) from error
    detected = track["detected"]
    if not detected or not detected["confident"]:
        raise Refusal(409, "choose_genre", "The genre is not clear enough to master automatically. Choose one.",
                      top=detected["top"] if detected else [])
    return detected["genre"]


def master_track(track, profile, genre, loudness, confirmed):
    folder = track_folder(track["track_id"])
    with working:
        audio, rate = sf.read(str(folder / "original.wav"), always_2d=True)
        try:
            output, report = master(audio, rate, profile, loudness, confirmed)
        except AlreadyMastered as error:
            raise Refusal(409, "already_mastered", str(error)) from error
        for old in folder.glob("master*"):
            old.unlink()
        write_wav(folder / "master.wav", output, rate)
    detected = track["detected"]["genre"] if track["detected"] else None
    database.add_master(track["track_id"], track["filename"], detected, genre,
                        report["before"]["loudness"], report["after"]["loudness"])
    base = f"/api/tracks/{track['track_id']}"
    return {"track_id": track["track_id"], "filename": track["filename"], "detected_genre": detected,
            "selected_genre": genre, "profile": profile, "original_url": f"{base}/original",
            "master_url": f"{base}/master", **report}


def genre_profile(genre):
    profile = released_profiles().get(genre)
    if not profile:
        raise Refusal(503, "no_profile", "This genre has no measured standard yet. Choose another genre.")
    return profile


# --- endpoints -------------------------------------------------------------

@app.get("/health")
def health():
    try:
        released_predictor()
        available = True
    except ModelUnavailable:
        available = False
    return {"status": "ok", "version": app.version, "model_available": available}


@app.get("/api/genres")
def genres():
    profiles = released_profiles()
    return {"genres": [{"id": g.id, "name": g.name, "profile": profiles.get(g.id)} for g in GENRES]}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    released_predictor()  # refuse before storing anything when there is no model
    return add_track(file)


class MasterRequest(BaseModel):
    track_id: uuid.UUID
    genre: str = "auto"
    loudness: Literal["genre", "streaming"] = "genre"
    confirm_mastered: bool = False


@app.post("/api/master")
def master_song(request: MasterRequest):
    released_predictor()
    track = read_track(request.track_id)
    genre = choose_genre(track, request.genre)
    return master_track(track, genre_profile(genre), genre, request.loudness, request.confirm_mastered)


@app.post("/api/master-batch")
def master_batch(files: list[UploadFile] = File(...), genre: str = Query("auto"),
                 loudness: Literal["genre", "streaming"] = Query("genre")):
    if len(files) > MAX_BATCH:
        raise Refusal(400, "too_many", f"Upload at most {MAX_BATCH} songs at once.")
    released_predictor()
    results = []
    for file in files:
        try:
            track = add_track(file)
            chosen = choose_genre(track, genre)
            results.append({"status": "mastered", **master_track(track, genre_profile(chosen), chosen, loudness, False)})
        except Refusal as refusal:
            code = refusal.detail["code"]
            results.append({**refusal.detail, "filename": display_name(file),
                            "status": code if code in ("choose_genre", "already_mastered") else "invalid"})
    done = [result for result in results if result["status"] == "mastered"]
    batch_id = str(uuid.uuid4())
    if done:
        folder = STORAGE / "batches"
        folder.mkdir(parents=True, exist_ok=True)
        used = set()
        with ZipFile(folder / f"{batch_id}.zip", "w", ZIP_STORED) as archive:
            for result in done:
                stem, copy = f"{Path(result['filename']).stem} - master", 1
                name = f"{stem}.wav"
                while name in used:
                    copy += 1
                    name = f"{stem} ({copy}).wav"
                used.add(name)
                archive.write(track_folder(result["track_id"]) / "master.wav", name)
    return {"results": results, "download_url": f"/api/batches/{batch_id}" if done else None}


@app.post("/api/match-reference")
def match_reference(reference: UploadFile = File(...), file: UploadFile = File(...)):
    target = add_track(reference, classify=False)
    shutil.rmtree(track_folder(target["track_id"]), ignore_errors=True)  # only its measurements are needed
    return master_track(add_track(file, classify=False), profile_from_reference(target["before"]), None, "genre", True)


@app.get("/api/tracks/{track_id}/original")
def original(track_id: uuid.UUID):
    read_track(track_id)
    return FileResponse(track_folder(track_id) / "original.wav", media_type="audio/wav")


@app.get("/api/tracks/{track_id}/master")
def download_master(track_id: uuid.UUID, format_name: str = Query("wav24", alias="format")):
    track, path = read_track(track_id), track_folder(track_id) / "master.wav"
    if not path.is_file():
        raise Refusal(404, "not_mastered", "This song has not been mastered yet.")
    try:
        with working:
            output = export(path, format_name)
    except ValueError as error:
        raise Refusal(400, "unsupported_format", str(error)) from error
    suffix = {"wav24": "", "flac": ""}.get(format_name, f" {format_name}")
    return FileResponse(output, media_type="audio/flac" if format_name == "flac" else "audio/wav",
                        filename=f"{Path(track['filename']).stem} - master{suffix}.{FORMATS[format_name][0]}")


@app.get("/api/batches/{batch_id}")
def download_batch(batch_id: uuid.UUID):
    path = STORAGE / "batches" / f"{batch_id}.zip"
    if not path.is_file():
        raise Refusal(404, "unknown_batch", "That batch is no longer stored.")
    return FileResponse(path, filename="masters.zip", media_type="application/zip")


@app.get("/api/history")
def history(limit: int = Query(20, ge=1, le=100)):
    return {"history": database.recent_masters(limit)}


class Feedback(BaseModel):
    track_id: uuid.UUID
    rating: int = Field(ge=1, le=5)
    comment: str = Field("", max_length=2000)


@app.post("/api/feedback")
def feedback(note: Feedback):
    database.add_feedback(str(note.track_id), note.rating, note.comment)
    return {"status": "saved"}


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False)
def unknown_endpoint(path: str):
    raise HTTPException(404, "Not found")


# Only frontend/ is public. Serving the project root would expose .env and the database.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="site")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("STUBBORN_MASTER_HOST", "127.0.0.1"),
                port=int(os.environ.get("STUBBORN_MASTER_PORT", "8001")))
