# Stubborn Master - Session Handoff

**Date:** 2026-08-15  
**Project:** `c:\Users\user\Desktop\projects\firstmlproj`  
**Current local URL:** `http://127.0.0.1:8001/index.html`

## Project Purpose

Stubborn Master is a FastAPI + PyTorch audio mastering application. It uses a Mixture-of-Experts model with genre/style routing, feature extraction from audio, DSP processing through Pedalboard, loudness normalization, analysis metrics, and a browser-based mastering console.

## Work Completed

### Repository organization

All Python code was moved out of the repository root:

- `backend/`
  - `server.py`
  - `master_app.py`
  - `model.py`
  - `app_database.py`
  - `auth.py`
  - `export_formats.py`
- `analysis/`
  - `audio_analysis.py`
  - `advanced_features.py`
  - `reference_matching.py`
- `training/`
  - `build_dataset.py`
  - `download_open_corpus.py`
  - `corpus_config.py`
  - `train_multi_target.py`
  - `evaluate_model.py`
  - `retrain_from_feedback.py`
- `frontend/`
  - organization notes

The root contains no `.py` files. Package imports use `backend.*`, `analysis.*`, and `training.*`.

### Tier 1

Implemented:

- Before/after audio metrics dashboard
- Loudness, peak, RMS, crest factor, headroom, LRA, and frequency balance analysis
- Native waveform rendering with browser canvas
- Original/mastered playback
- Eight-second A/B playback switching
- Auto genre routing
- Forced HipHop, EDM, Acoustic, and Metal routing
- Custom four-expert blends
- Batch mastering for up to 10 files
- ZIP download for batch results
- SQLite presets
- Processing history API and UI

### Tier 2

Implemented:

- Reference-track profile extraction
- Reference loudness and spectrum matching
- Per-band compression/activity visualization
- User feedback and comments
- SQLite feedback storage
- WAV 16-bit and 24-bit export
- FLAC export
- Mid-Side WAV export
- Manual feedback retraining pipeline

MP3 export is gated by an external encoder. The Docker image installs `ffmpeg`, but the current Windows environment did not have `ffmpeg` or `pydub` installed.

### Tier 3

Implemented:

- Reusable production style signatures
- Style mastering endpoint
- Added style profiles:
  - Bright Pop
  - Heavy Electronic
  - Warm Hip-Hop
  - Intimate
  - Lo-fi
  - Indie Rock
  - Cinematic
  - Neo-Soul
  - Drum and Bass
  - Ambient
- Heuristic vocal enhancement with:
  - Vocal confidence estimate
  - Presence boost
  - Warmth/body support
  - High-frequency de-essing behavior
  - Limiting
- Loudness-wars detector with LUFS, crest-factor, warning level, and recommendations
- Mixing assistant with stem role suggestions, levels, panning, effects, and phase advice

Important limitation: vocal enhancement is DSP/heuristic based, not a genuinely trained neural vocal expert. Paired vocal training data is still needed for that.

### Tier 4

Implemented locally:

- Registration and login
- PBKDF2 password hashing
- Signed expiring bearer tokens using HMAC
- Account endpoint
- Free-tier quota of 3 masters/month
- Local Pro/Studio activation for testing
- Usage tracking
- Authenticated remote mastering endpoint
- Admin stats endpoint
- Admin dashboard shell in `admin.html`
- `/health` readiness endpoint

Not fully live:

- Stripe checkout is credential-gated. It requires `STRIPE_SECRET_KEY` and Stripe price IDs.
- This is still a local SQLite application, not yet a production multi-instance database setup.

## Training Work Completed

The original local dataset contained 29 WAV tracks across four folders:

- HipHop
- EDM
- Acoustic
- Metal

A licensed corpus expansion was added from the Free Music Archive (FMA):

- 16 individually downloaded tracks
- Stored under `corpus/audio/`
- Manifest stored at `corpus/manifest.jsonl`
- Manifest includes source, source URL, track ID, artist, title, genre family, track file, and Creative Commons license URL
- Downloader filters CC-BY and CC-BY-SA records
- FMA metadata source: `https://os.unil.cloud.switch.ch/fma/fma_metadata.zip`
- FMA audio storage host: `https://files.freemusicarchive.org/storage-freemusicarchive-org/`

The matrix was rebuilt as:

- `X_dataset.npy`: `(45, 25)`
- `Y_dataset.npy`: `(45, 20)`

The feature vector is 25-dimensional:

- 20 mel-spectrogram bins
- 4 MFCC means
- 1 spectral rolloff value

The target curves are engineered producer-style curves. They are not paired professional mastered targets.

The MoE training was improved with explicit routing supervision:

- HipHop/Soul -> HipHop expert
- EDM/Ambient/Lo-fi -> EDM expert
- Acoustic/Indie -> Acoustic expert
- Metal -> Metal expert

Latest audit result:

```json
{
  "tracks_audited": 45,
  "routing_accuracy": 1.0,
  "mean_parameter_magnitude": 0.8635724186897278
}
```

This is training-set routing accuracy, not generalization accuracy.

Training artifacts:

- `mastering_brain.pth`
- `feature_scaler.pkl`
- dated `mastering_brain_YYYYMMDD_HHMMSS.pth` backup
- `training_report.json`
- `training_sources.json`
- `training_families.json`

## Important Bug Fixes

1. The redesigned frontend had accidental leading `+` characters in its inline JavaScript. This caused a JavaScript parse error, which made the browse button and every other control inert. The markers were removed.
2. `analysis/audio_analysis.py` had an STFT-axis bug. It used the time-axis frequency mask and caused HTTP 500 after mastering completed. The frequency output from `scipy.signal.stft` was corrected to the first return value and the mask now indexes `reduction[mask, :]`.
3. A duplicate `/api/master` route caused by an accidental decorator was removed.
4. Package imports and model/storage paths were updated after moving Python files into folders.
5. `python -m backend.server` is the correct launch command. `python manage.py runserver` is invalid because this is not a Django project.

## Current Launch Commands

### Local server

```powershell
cd c:\Users\user\Desktop\projects\firstmlproj
python -m backend.server
```

Open:

```text
http://127.0.0.1:8001/index.html
```

Health check:

```powershell
Invoke-WebRequest http://127.0.0.1:8001/health -UseBasicParsing
```

### Training

```powershell
python training/download_open_corpus.py --metadata-only --limit 16
python training/download_open_corpus.py --download-audio --limit 16
python -m training.build_dataset --include-corpus
python -m training.train_multi_target
python -m training.evaluate_model
```

### Docker

Docker files exist:

- `Dockerfile`
- `docker-compose.yml`
- `.dockerignore`
- `.env.example`
- `requirements.txt`

The Docker daemon was not running in the previous session, so the image was not built locally.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

## Current Validation Status

Passed:

- `python -m compileall backend analysis training`
- Pylance diagnostics on touched Python files
- `backend.server` import
- FastAPI `/health`
- FastAPI `/api/styles`
- Browser JavaScript parse check
- Browser browse/file input handler check
- Real browser upload using `dataset/hiphop/Animal_UnmasteredWAV.wav`
- Real mastering request returned HTTP 200
- Result panel rendered in browser
- Metrics rendered in browser
- Refreshed model inference on licensed FMA audio
- 45-track training matrix build
- Supervised MoE retraining
- Routing audit
- Cached inference engine validation
- Unsupported upload returns HTTP 415
- `pytest -q tests/test_api.py`: 5 passed
- Full mocked feature suite covers mastering, batch, reference, styles, vocals, loudness, mixing, exports, feedback, history, auth, subscriptions, remote mastering, and checkout gating
- Production-mode secret guard rejects missing `STUBBORN_MASTER_SECRET`
- Docker client is installed but Docker Desktop Linux engine is unavailable
- Long-track dashboard analysis reduced from 134.7 seconds to 10.87 seconds
- End-to-end long-track mastering request reduced from about 101 seconds to 7.08 seconds

## Known Issues and Risks

### High priority

1. The model is trained on 45 examples, which is far too small for reliable industry-level mastering.
2. Target curves are hand-designed rather than derived from paired unmastered/mastered examples.
3. Training-set routing accuracy is not a meaningful held-out quality metric.
5. Authenticated quota handling is not applied consistently to every expensive endpoint.
6. SQLite is not appropriate for a scaled multi-worker deployment without additional design.
8. The browser still uses Tailwind Play CDN and Google Fonts, which is suitable for development but not ideal for production.
9. The Docker build was not run because Docker Desktop's Linux engine was unavailable.

### Medium priority

1. Add proper train/validation/test splits by artist and track family.
2. Add held-out routing and parameter metrics.
3. Cache feature extraction and model loading.
4. Add structured logging instead of debug `print()` statements.
5. Add cleanup/retention policies for `web_storage` and temporary exports.
6. Add content-type and byte-size validation at the stream level.
7. Add tests for all API routes and model inference.
8. Add a proper API error component in the UI.
9. Add download format feedback and working MP3 export in local Windows development.
10. Improve route taxonomy beyond four neural experts or add a learned style embedding.

## Latest Improvements (2026-08-19)

- `backend/master_app.py` now caches the PyTorch model and feature scaler with `lru_cache`, avoiding repeated disk loads per request.
- `analysis/audio_analysis.py` bounds expensive metrics/FFT/STFT/loudness analysis to a 90-second representative window. Full-resolution mastering remains unchanged.
- `backend/server.py` now uses a shared chunked upload saver with a 250 MB limit.
- Unsupported file extensions now return HTTP 415.
- Authenticated batch mastering now checks the remaining monthly quota before processing and increments usage per track.
- Training scripts support both package execution and direct script execution where practical.
- Browser UI now refreshes account quota after login and after a successful master.
- A runtime export selector is injected into the result header when a result is available.
- Added `tests/test_api.py` and `pyproject.toml` pytest configuration.
- Added `BUSINESS_MODEL.md` with customer segments, pricing hypotheses, differentiation, risks, and launch sequence.
- Added production-mode secret enforcement and configurable CORS origins.
- Added authenticated subscription/remote mastering/checkout release tests.

The old handoff statement that model loading happens on every request is now obsolete; the cache is implemented. The old statement that upload-size enforcement is missing is also obsolete; the chunked saver is implemented, though content sniffing and exact audio duration limits remain future work.

## Recommended Next Session Prompt

Use this prompt to resume:

> Continue work on the Stubborn Master project at `c:\Users\user\Desktop\projects\firstmlproj`. Read `SESSION_HANDOFF.md` first and inspect current files before editing. The project is a FastAPI + PyTorch audio mastering app organized into `backend/`, `analysis/`, `training/`, and `frontend/`. The current model was retrained on 45 examples: 29 local WAV tracks plus 16 individually downloaded Free Music Archive CC-BY/CC-BY-SA tracks. The current checkpoint is `mastering_brain.pth`. The browser upload flow and metrics pipeline are working after fixing the frontend JavaScript parse bug and STFT-axis bug. The next priority is to make the model genuinely production-grade: add artist-independent train/validation/test splits, use paired or expert-approved mastered targets where licensing permits, cache the model at server startup, enforce upload size/content validation, add API tests, and improve deployment readiness. Do not claim industry-level quality from training-set accuracy. Validate every change with an executable test and keep the live server working on port 8001.

## Design References Used

The UI direction was informed by current public documentation and examples from:

- Tailwind CSS Play CDN documentation: `https://tailwindcss.com/docs/installation/play-cdn`
- Flowbite sidebar/application-shell patterns: `https://flowbite.com/docs/components/sidebar/`
- Flowbite progress patterns: `https://flowbite.com/docs/components/progress/`
- FastAPI Docker deployment guidance: `https://fastapi.tiangolo.com/deployment/docker/`
- FastAPI worker/deployment guidance: `https://fastapi.tiangolo.com/deployment/server-workers/`
- Docker build best practices: `https://docs.docker.com/build/building/best-practices/`
- Free Music Archive dataset repository and licensing notes: `https://github.com/mdeff/fma`
