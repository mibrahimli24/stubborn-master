from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import shutil, os, uuid
from pathlib import Path
from backend.master_app import run_production_master
from analysis.reference_matching import apply_reference_profile, extract_reference_profile
from analysis.audio_analysis import analyze_files
from backend.app_database import add_feedback, add_history, add_preset, connect, get_preset, get_usage, get_user, has_users, increment_usage, initialize, list_presets, recent_history, admin_stats, create_user, set_subscription
from backend.export_formats import export_audio
from zipfile import ZipFile
from analysis.advanced_features import STYLE_SIGNATURES, apply_style, enhance_vocals, loudness_wars, mixing_advice
from backend.auth import create_token, current_user, hash_password, verify_password
from datetime import datetime, timezone
import soundfile as sf

app = FastAPI(title="Stubborn Master API", version="1.1.0", docs_url="/docs", redoc_url="/redoc")
cors_origins = [origin.strip() for origin in os.environ.get("STUBBORN_MASTER_CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = str(PROJECT_ROOT / "web_storage")
os.makedirs(UPLOAD_DIR, exist_ok=True)
initialize()


def safe_name(filename):
    return os.path.basename(filename or "track.wav").replace(" ", "_")


TIER_LIMITS = {"free": 3, "pro": 999999, "studio": 999999}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".m4a"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024


@app.get("/health")
async def health():
    return {"status": "ok", "service": "stubborn-master", "version": "1.1"}


def validate_upload(filename):
    safe_filename = safe_name(filename)
    if os.path.splitext(safe_filename)[1].lower() not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported audio format")
    return safe_filename


def save_upload(upload, destination):
    total = 0
    with open(destination, "wb") as buffer:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                buffer.close()
                os.remove(destination)
                raise HTTPException(status_code=413, detail="Audio upload exceeds the 250 MB limit")
            buffer.write(chunk)
    return total


def optional_user(authorization):
    if not authorization:
        return None
    return current_user(authorization)


def check_quota(user):
    if not user:
        return
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    usage = get_usage(user["id"], month)
    if usage["tracks_processed"] >= TIER_LIMITS.get(user["tier"], 3):
        raise HTTPException(status_code=429, detail="Monthly mastering limit reached")

def parse_blend(blend):
    if not blend:
        return None
    try:
        values = [float(value) for value in blend.split(",")]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Blend must contain four comma-separated numbers") from exc
    if len(values) != 4 or any(value < 0 for value in values) or sum(values) <= 0:
        raise HTTPException(status_code=400, detail="Blend must contain four non-negative values with a positive total")
    return values


@app.post("/api/master")
async def master_audio(file: UploadFile = File(...), genre: str = Query(default="auto"), blend: str | None = None,
                      preset_id: int | None = Query(default=None, ge=1), authorization: str | None = Header(default=None)):
    user = optional_user(authorization)
    check_quota(user)
    genre = genre.lower()
    if genre != "auto" and genre not in ("hiphop", "edm", "acoustic", "metal"):
        raise HTTPException(status_code=400, detail="Genre must be auto, hiphop, edm, acoustic, or metal")
    preset = get_preset(preset_id) if preset_id else None
    if preset_id and not preset:
        raise HTTPException(status_code=404, detail="Preset not found")
    eq_override = {"low": preset["eq_low"], "mid": preset["eq_mid"], "high": preset["eq_high"]} if preset else None
    filename = validate_upload(file.filename)
    track_id = str(uuid.uuid4())
    raw_path = os.path.join(UPLOAD_DIR, f"raw_{filename}")
    master_path = os.path.join(UPLOAD_DIR, f"mastered_{filename}")
    save_upload(file, raw_path)
    res = run_production_master(raw_path, master_path, genre=genre, blend=parse_blend(blend), eq_override=eq_override)
    analysis = analyze_files(raw_path, master_path)
    add_history(track_id, filename, res["ratios"])
    if user:
        increment_usage(user["id"], datetime.now(timezone.utc).strftime("%Y-%m"))
    return {"track_id": track_id, "orig": f"/api/download/raw_{filename}", "mast": f"/api/download/mastered_{filename}",
            "ratios": res["ratios"], "analysis": analysis, "exports": f"/api/export/mastered_{filename}"}


class AccountRequest(BaseModel):
    email: str
    password: str


@app.post("/api/auth/register")
async def register(account: AccountRequest):
    email = account.email.strip().lower()
    if "@" not in email or len(account.password) < 8:
        raise HTTPException(status_code=400, detail="Use a valid email and password of at least 8 characters")
    if get_user(email):
        raise HTTPException(status_code=409, detail="Email already registered")
    first_user = not has_users()
    user_id = create_user(email, hash_password(account.password), is_admin=first_user)
    user = {"id": user_id, "email": email, "tier": "free", "is_admin": int(first_user)}
    return {"token": create_token(user), "user": user}


@app.post("/api/auth/login")
async def login(account: AccountRequest):
    user = get_user(account.email.strip().lower())
    if not user or not verify_password(account.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"token": create_token(user), "user": {key: user[key] for key in ("id", "email", "tier", "is_admin")}}


@app.get("/api/account")
async def account_info(authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    usage = get_usage(user["id"], month)
    return {"user": {key: user[key] for key in ("id", "email", "tier", "is_admin")}, "month": month,
            "tracks_used": usage["tracks_processed"], "tracks_limit": TIER_LIMITS.get(user["tier"], 3)}


@app.post("/api/master-batch")
async def master_batch(files: list[UploadFile] = File(...), genre: str = Query(default="auto"), blend: str | None = None,
                      preset_id: int | None = Query(default=None, ge=1), authorization: str | None = Header(default=None)):
    user = optional_user(authorization)
    if user:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        usage = get_usage(user["id"], month)
        limit = TIER_LIMITS.get(user["tier"], 3)
        if usage["tracks_processed"] + len(files) > limit:
            raise HTTPException(status_code=429, detail="Batch exceeds your remaining monthly mastering quota")
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 1 and 10 audio files")
    batch_id = uuid.uuid4().hex
    batch_dir = os.path.join(UPLOAD_DIR, "batches", batch_id)
    os.makedirs(batch_dir, exist_ok=True)
    results = []
    for file in files:
        filename = validate_upload(file.filename)
        raw_path = os.path.join(batch_dir, f"raw_{filename}")
        master_path = os.path.join(batch_dir, f"mastered_{filename}")
        save_upload(file, raw_path)
        preset = get_preset(preset_id) if preset_id else None
        if preset_id and not preset:
            raise HTTPException(status_code=404, detail="Preset not found")
        eq_override = {"low": preset["eq_low"], "mid": preset["eq_mid"], "high": preset["eq_high"]} if preset else None
        res = run_production_master(raw_path, master_path, genre=genre, blend=parse_blend(blend), eq_override=eq_override)
        analysis = analyze_files(raw_path, master_path)
        track_id = str(uuid.uuid4())
        add_history(track_id, filename, res["ratios"])
        if user:
            increment_usage(user["id"], datetime.now(timezone.utc).strftime("%Y-%m"))
        results.append({"track_id": track_id, "filename": filename, "ratios": res["ratios"], "analysis": analysis})

    zip_path = os.path.join(UPLOAD_DIR, "batches", f"{batch_id}.zip")
    with ZipFile(zip_path, "w") as archive:
        for result in results:
            archive.write(os.path.join(batch_dir, f"mastered_{result['filename']}"), arcname=f"mastered_{result['filename']}")
    return {"batch_id": batch_id, "processed": len(results), "results": results,
            "download": f"/api/download-batch/{batch_id}"}


@app.get("/api/download-batch/{batch_id}")
async def download_batch(batch_id: str):
    zip_path = os.path.join(UPLOAD_DIR, "batches", f"{safe_name(batch_id)}.zip")
    if not os.path.isfile(zip_path):
        raise HTTPException(status_code=404, detail="Batch not found")
    return FileResponse(zip_path, filename=f"stubborn-master-{batch_id}.zip", media_type="application/zip")


@app.post("/api/master-to-reference")
async def master_to_reference(reference: UploadFile = File(...), user_track: UploadFile = File(...)):
    if not reference.filename or not user_track.filename:
        raise HTTPException(status_code=400, detail="Both reference and user track are required")

    reference_name = validate_upload(reference.filename)
    track_name = validate_upload(user_track.filename)
    reference_path = os.path.join(UPLOAD_DIR, f"reference_{reference_name}")
    raw_path = os.path.join(UPLOAD_DIR, f"raw_{track_name}")
    matched_path = os.path.join(UPLOAD_DIR, f"matched_{track_name}")

    save_upload(reference, reference_path)
    save_upload(user_track, raw_path)

    try:
        profile = extract_reference_profile(reference_path)
        import soundfile as sf
        audio, sample_rate = sf.read(raw_path)
        matched, adjustments = apply_reference_profile(audio, sample_rate, profile)
        sf.write(matched_path, matched, sample_rate)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Unable to process audio: {exc}") from exc

    return {
        "orig": f"/api/download/raw_{track_name}",
        "matched": f"/api/download/matched_{track_name}",
        "reference": profile,
        "adjustments": adjustments,
    }


@app.get("/api/styles")
async def available_styles():
    return {"styles": [{"id": key, **value} for key, value in STYLE_SIGNATURES.items()]}


@app.post("/api/master-in-style")
async def master_in_style(file: UploadFile = File(...), style: str = Query(...)):
    filename = validate_upload(file.filename)
    source_path = os.path.join(UPLOAD_DIR, f"style_raw_{filename}")
    output_path = os.path.join(UPLOAD_DIR, f"styled_{filename}")
    save_upload(file, source_path)
    try:
        audio, sample_rate = sf.read(source_path)
        mastered, signature = apply_style(audio, sample_rate, style)
        sf.write(output_path, mastered, sample_rate)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"style": style, "signature": signature, "file": f"/api/download/styled_{filename}"}


@app.post("/api/enhance-vocals")
async def vocal_enhancement(file: UploadFile = File(...)):
    filename = validate_upload(file.filename)
    source_path = os.path.join(UPLOAD_DIR, f"vocal_raw_{filename}")
    output_path = os.path.join(UPLOAD_DIR, f"vocals_{filename}")
    save_upload(file, source_path)
    try:
        audio, sample_rate = sf.read(source_path)
        enhanced, diagnostics = enhance_vocals(audio, sample_rate)
        sf.write(output_path, enhanced, sample_rate)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"diagnostics": diagnostics, "file": f"/api/download/vocals_{filename}"}


@app.post("/api/loudness-check")
async def loudness_check(file: UploadFile = File(...)):
    try:
        audio, sample_rate = sf.read(file.file)
        return loudness_wars(audio, sample_rate)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/mix-assistant")
async def mix_assistant(files: list[UploadFile] = File(...), labels: str = Query(default="")):
    names = [value.strip() for value in labels.split(",") if value.strip()]
    stems = [{"label": names[index] if index < len(names) else safe_name(file.filename)} for index, file in enumerate(files)]
    return {"advice": mixing_advice(stems), "phase_check": "Confirm correlation stays above 0 after stereo processing"}


@app.post("/api/master-remote")
async def master_remote(file: UploadFile = File(...), genre: str = Query(default="auto"), authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    check_quota(user)
    filename = validate_upload(file.filename)
    raw_path = os.path.join(UPLOAD_DIR, f"remote_raw_{filename}")
    output_path = os.path.join(UPLOAD_DIR, f"remote_mastered_{filename}")
    save_upload(file, raw_path)
    try:
        result = run_production_master(raw_path, output_path, genre=genre)
        increment_usage(user["id"], datetime.now(timezone.utc).strftime("%Y-%m"))
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "success", "ratios": result["ratios"], "output": f"/api/download/remote_mastered_{filename}"}


@app.post("/api/subscription/activate")
async def activate_subscription(tier: str = Query(...), authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    if tier not in ("free", "pro", "studio"):
        raise HTTPException(status_code=400, detail="Unknown subscription tier")
    set_subscription(user["id"], tier, provider_id="local-demo")
    return {"status": "active", "tier": tier, "note": "Local activation enabled; connect Stripe for live billing."}


@app.post("/api/create-checkout")
async def create_checkout(tier: str = Query(...), authorization: str | None = Header(default=None)):
    current_user(authorization)
    if not os.environ.get("STRIPE_SECRET_KEY"):
        raise HTTPException(status_code=503, detail="Stripe is not configured. Set STRIPE_SECRET_KEY and price IDs to enable checkout.")
    raise HTTPException(status_code=501, detail="Stripe checkout configuration is present but price mapping is not configured")


@app.get("/api/admin/stats")
async def get_admin_stats(authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    if not user["is_admin"]:
        raise HTTPException(status_code=403, detail="Admin access required")
    return admin_stats()


@app.get("/api/admin/users")
async def get_admin_users(authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    if not user["is_admin"]:
        raise HTTPException(status_code=403, detail="Admin access required")
    return {"stats": admin_stats()}

class FeedbackRequest(BaseModel):
    track_id: str
    rating: int
    comment: str = ""


@app.post("/api/feedback")
async def submit_feedback(feedback: FeedbackRequest):
    if not 1 <= feedback.rating <= 5:
        raise HTTPException(status_code=400, detail="Rating must be between 1 and 5")
    add_feedback(feedback.track_id, feedback.rating, feedback.comment[:2000])
    return {"status": "saved"}


@app.get("/api/history")
async def get_history(limit: int = Query(default=20, ge=1, le=100)):
    return {"history": recent_history(limit)}


class PresetRequest(BaseModel):
    name: str
    eq_low: float
    eq_mid: float
    eq_high: float


@app.get("/api/presets")
async def get_presets():
    return {"presets": list_presets()}


@app.post("/api/presets")
async def save_preset(preset: PresetRequest):
    if not preset.name.strip():
        raise HTTPException(status_code=400, detail="Preset name is required")
    if any(abs(value) > 12 for value in (preset.eq_low, preset.eq_mid, preset.eq_high)):
        raise HTTPException(status_code=400, detail="Preset EQ values must be between -12 and 12 dB")
    preset_id = add_preset(preset.name.strip()[:80], preset.eq_low, preset.eq_mid, preset.eq_high)
    return {"id": preset_id, "status": "saved"}


@app.get("/api/export/{name}")
async def export_master(name: str, format_name: str = Query(default="wav24", alias="format")):
    source_path = os.path.join(UPLOAD_DIR, safe_name(name))
    if not os.path.isfile(source_path):
        raise HTTPException(status_code=404, detail="Mastered file not found")
    try:
        output_path, extension = export_audio(source_path, format_name)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(output_path, filename=f"{os.path.splitext(safe_name(name))[0]}.{extension}", media_type="audio/wav")


@app.get("/api/download/{name}")
async def get_file(name: str):
    path = os.path.join(UPLOAD_DIR, safe_name(name))
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav")


app.mount("/", StaticFiles(directory=str(PROJECT_ROOT), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)