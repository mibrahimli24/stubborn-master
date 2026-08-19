# 🎵 Stubborn Master - AI Mixing & Mastering System

An intelligent, ML-powered audio mastering engine that automatically optimizes your music tracks using a Mixture-of-Experts neural network trained on 4 professional music genres.

**Status:** ✅ Production Ready (v1.0)  
**Last Updated:** July 12, 2026

### Deployment

Local production-style launch:

```powershell
Copy-Item .env.example .env
python -m backend.server
```

Container launch:

```powershell
docker compose up --build
```

The readiness endpoint is `GET /health`. The container runs one Uvicorn process, keeps `web_storage` in a named volume, installs the system audio libraries needed for common formats, and runs as a non-root user. Scale containers at the platform/load-balancer layer rather than adding workers inside this image.

### Training Expansion

The current trained matrix contains 45 tracks: the original local WAV set plus 16 individually downloaded FMA tracks. The FMA records are stored in `corpus/manifest.jsonl` with source, artist, title, track ID, genre family, and Creative Commons license URL. The audio is stored under `corpus/audio/`.

FMA audio is not scraped from commercial releases. The downloader accepts only CC-BY and CC-BY-SA records and retrieves tracks individually from the official FMA storage host. To reproduce the corpus setup:

```powershell
python training/download_open_corpus.py --metadata-only --limit 16
python training/download_open_corpus.py --download-audio --limit 16
python -m training.build_dataset --include-corpus
python -m training.train_multi_target
python -m training.evaluate_model
```

Training now includes explicit routing-family supervision for HipHop/Soul, EDM/Ambient/Lo-fi, Acoustic/Indie, and Metal. The latest model is `mastering_brain.pth`; each run also creates a dated backup and `training_report.json`.
---

## 🚀 Features

### Current Capabilities (v1.0)
- ✅ **AI-Powered Mastering** - Trained on 4-genre dataset (HipHop, EDM, Acoustic, Metal)
- ✅ **Mixture-of-Experts Architecture** - Genre-specific expert networks for optimal processing
- ✅ **Expert Routing Visualization** - See which genre expert was selected for your track
- ✅ **Intelligent EQ** - Automatic 3-band equalization (Low/Mid/High)
- ✅ **Loudness Normalization** - Standardizes to -14 LUFS (industry standard)
- ✅ **Simple Web Interface** - Drag-and-drop upload, instant download
- ✅ **Batch Testing** - Upload multiple tracks simultaneously
- ✅ **Professional Audio Processing** - Using Pedalboard DSP library

### Coming Soon (Roadmap)
See [ROADMAP.md](ROADMAP.md) for complete feature roadmap including:
- Reference track matching
- A/B comparison mode
- Style transfer mastering
- Vocal enhancement expert
- Freemium SaaS model with Stripe payments
- DAW plugin integration

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    WEB INTERFACE                        │
│              (HTML + Tailwind CSS)                      │
├─────────────────────────────────────────────────────────┤
│                   FastAPI BACKEND                       │
│    (Handles uploads, orchestrates processing)           │
├─────────────────────────────────────────────────────────┤
│        ML INFERENCE ENGINE (PyTorch)                    │
│    ┌─────────────────────────────────────────────┐     │
│    │   Gating Network (Genre Detection)          │     │
│    │         ↓         ↓         ↓       ↓       │     │
│    │   [HipHop] [EDM] [Acoustic] [Metal]         │     │
│    │   Expert   Expert  Expert   Expert          │     │
│    │         Blended Output (6 DSP params)       │     │
│    └─────────────────────────────────────────────┘     │
├─────────────────────────────────────────────────────────┤
│           DSP PROCESSING CHAIN (Pedalboard)             │
│    EQ (3 bands) → Limiter → Loudness Norm              │
├─────────────────────────────────────────────────────────┤
│           AUDIO OUTPUT (Mastered Track)                 │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.13+
- pip or conda

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/stubborn-master.git
cd stubborn-master
```
3. **Start the server**  
```bash
python -m backend.server
```
```

3. **Start the server**
```bash
├── backend/                # FastAPI, model, auth, database, exports
│   ├── server.py
│   ├── master_app.py
│   └── model.py
```

Edit `backend/server.py` to change port:
```
Navigate to: http://127.0.0.1:8001
Edit `backend/master_app.py` to change target LUFS:

5. **Upload and master!**
python training/retrain_from_feedback.py
- System automatically detects genre and applies mastering
- View expert routing percentages
- Download the mastered track

---

## 📋 Requirements

See `requirements.txt` for full list. Key dependencies:

```
# Audio Processing
librosa==0.11.0
soundfile==0.14.0
pedalboard==0.9.24
pyloudnorm==0.2.0

# Machine Learning
torch
scikit-learn
numpy

# Web Framework
fastapi
uvicorn

# Data Processing
joblib
scipy
```

---

## 📂 Project Structure

```
stubborn-master/
├── master_app.py           # Main mastering inference engine
├── model.py                # PyTorch Mixture-of-Experts architecture
├── train_multi_target.py   # Training script for model
├── server.py               # FastAPI backend server
├── index.html              # Web UI (drag-drop interface)
│
├── dataset/                # Training data (4 genres)
│   ├── hiphop/
│   ├── edm/
│   ├── acoustic/
│   └── metal/
│
├── web_storage/            # Processed files (raw + mastered)
│   ├── raw_*.wav
│   └── mastered_*.wav
│
├── mastering_brain.pth     # Trained model weights
├── cluster_centers.npy     # Genre clustering centers
├── X_dataset.npy           # Training features (25 dimensions)
├── Y_dataset.npy           # Training targets (frequency response)
├── feature_scaler.pkl      # Feature normalization scaler
│
├── ROADMAP.md              # Complete feature roadmap
├── README.md               # This file
└── requirements.txt        # Python dependencies
```

---

## 🎯 How It Works

### 1. Upload Audio
User selects `.wav` or `.mp3` file via web interface.

### 2. Feature Extraction
System analyzes audio to extract 25-dimensional feature vector:
- 20 mel-spectrogram frequency bins
- 4 MFCC coefficients (timbral characteristics)
- 1 spectral rolloff (brightness)

### 3. Genre Classification
Gating network detects which of 4 genres the track is closest to:
- **HipHop** - Punchy, compressed, warm
- **EDM** - Loud, bright, energetic
- **Acoustic** - Dynamic, natural, intimate
- **Metal** - Heavy, dark, distorted

### 4. Expert Routing
Mixture-of-Experts architecture blends 4 specialized experts:
- Each expert trained on genre-specific professional masters
- Outputs 6 DSP parameters per expert
- Final output = weighted blend based on genre probability

### 5. DSP Processing
6 model outputs mapped to real audio processing:
```
Output[0] → Low-End EQ Gain (100Hz)
Output[1] → Mid-Range EQ Gain (2.5kHz)
Output[2] → High-End EQ Gain (9kHz)
Output[3] → Compressor Threshold
Output[4] → Compressor Ratio
Output[5] → Stereo Width
```

### 6. Loudness Normalization
Final mastered track normalized to -14 LUFS (Spotify standard) with safety limiter.

### 7. Download
User downloads mastered audio from `web_storage/mastered_*.wav`

---

## 📊 Example Results

| Track | Genre | Expert Routing | Result |
|-------|-------|----------------|--------|
| Animal_Unmastered.wav | HipHop | 89.28% HipHop | +6dB Low, -6dB Mid, -8dB High |
| DadsGlad_Unmastered.wav | Acoustic | 53.75% Acoustic | -0.55dB Low, +8dB Mid, -4.6dB High |
| DreamState_Unmastered.wav | EDM | 94.6% HipHop* | +6dB Low, -8dB Mid, -7.5dB High |

*Note: Genre classification can be manually overridden in future versions (Tier 1.3)

---

## 🔧 Configuration

### Port Settings
Edit `server.py` to change port:
```python
uvicorn.run(app, host="127.0.0.1", port=8001)
```

### Target Loudness
Edit `master_app.py` to change target LUFS:
```python
target_lufs = -14.0  # Change to any value (-12 for streaming, -16 for high quality)
```

### Model Selection
Switch between trained models:
```python
brain.load_state_dict(torch.load("mastering_brain.pth", map_location=torch.device('cpu')))
# Change to: mastering_brain_20260712.pth  # Dated versions
```

---

## 🚀 Usage Examples

### Web Interface (Easiest)
1. Go to `http://127.0.0.1:8001/index.html`
2. Drag audio file onto upload area
3. Wait 5-10 seconds for processing
4. Click "MASTERED" button to listen
5. Click "Download Master" to save

### Reference Track Matching
1. In the "Match a reference track" section, choose a finished reference track.
2. Choose the unmastered track to process.
3. Click "MATCH TO REFERENCE" to align the track's three-band frequency balance and loudness with the reference.
4. Play or download the matched result from the mastering result panel.

The API endpoint is `POST /api/master-to-reference` with multipart fields `reference` and `user_track`. It returns the reference loudness, crest factor, spectrum profile, EQ adjustments, and download paths.

### Tier 2 API Features
- `POST /api/feedback` stores a 1-5 rating and optional comment for a mastered track.
- `GET /api/history` returns recent mastering records.
- `GET /api/export/{filename}?format=wav24|wav16|flac|mid-side` creates the selected export format.
- `python retrain_from_feedback.py` runs the manual positive-feedback retraining pipeline and saves a timestamped model backup.

MP3 export is intentionally reported as unavailable until an external encoder such as `ffmpeg` is installed; the other export formats require no extra encoder.

### Push This Version to GitHub

The repository is already connected to `origin` on the `main` branch. Raw datasets, downloaded corpus audio, runtime storage, and generated training matrices are intentionally ignored because they are large or machine-local. The small production checkpoint and scaler remain included so a clone can run the app.

Before pushing, review the exact files Git will stage:

```powershell
git status --short
git add -A
git status --short
git diff --cached --stat
```

The current branch is `main` and the remote is `https://github.com/mibrahimli24/stubborn-master.git`. Push the reviewed changes with:

```powershell
git commit -m "Prepare production mastering platform"
git push origin main
```

GitHub Actions will then run compilation and the API release suite from `.github/workflows/ci.yml`. Do not force-push or use `git reset --hard`; the previous Tier 1 commit is already on the remote and these changes should be added on top of it.

### Tier 1 Controls
- Select `Auto-detect`, a forced genre expert, or `Custom blend` before mastering.
- Save EQ presets and apply them from the preset selector.
- Upload multiple tracks in the Batch mastering section and download one ZIP archive.
- Use the two waveform canvases and A/B controls to compare the original and mastered audio.
- Metrics and mastering history are returned by the API and shown in the result panel.

The repository now includes `backend/`, `analysis/`, `training/`, and `frontend/` organization folders. Root scripts remain as compatibility entry points for the existing local workflow.

### Advanced and Business APIs
- `GET /api/styles` and `POST /api/master-in-style?style=...` provide reusable mastering styles.
- `POST /api/enhance-vocals` applies confidence-guided presence, warmth, de-essing, and limiting.
- `POST /api/loudness-check` returns LUFS, crest factor, warnings, and recommendations.
- `POST /api/mix-assistant` accepts stem labels and returns level, pan, effect, and phase guidance.
- `POST /api/auth/register` and `/api/auth/login` issue signed expiring bearer tokens.
- Authenticated accounts receive the free monthly quota; `/api/subscription/activate?tier=pro|studio` enables local tier testing.
- `POST /api/master-remote` is the authenticated endpoint for DAW/script integrations.
- `GET /api/admin/stats` and `admin.html` provide protected local operations analytics.

Live Stripe checkout remains disabled until `STRIPE_SECRET_KEY` and price IDs are configured. Vocal enhancement is intentionally confidence-guided until paired vocal training data is available; this is safer than shipping an untrained neural model.

### Command Line
```bash
python master_app.py dataset/hiphop/Animal_UnmasteredWAV.wav output.wav
```

### Python Script
```python
from master_app import run_production_master

run_production_master(
    input_path="my_song.wav",
    output_path="my_song_mastered.wav"
)
```

---

## 📈 Performance

- **Processing Speed:** ~5-10 seconds per track (GPU: <2 seconds)
- **Memory Usage:** ~1-2 GB (peak)
- **Accuracy:** Genre detection 85-90% accuracy
- **Audio Quality:** 24-bit WAV preservation
- **Batch Limit:** 10 files simultaneously

---

## 🎓 Training Your Own Model

If you have access to unmastered training data:

```bash
# 1. Organize training data
# dataset/
#   hiphop/
#     track1.wav
#     track2.wav
#   edm/
#     ...

# 2. Build dataset
python build_dataset.py

# 3. Train model
python train_multi_target.py

# 4. Model saves as: mastering_brain.pth
```

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'soundfile'"
```bash
pip install soundfile
```

### "Port 8001 already in use"
Change port in `server.py`:
```python
uvicorn.run(app, host="127.0.0.1", port=8002)  # New port
```

### "Feature vector shape mismatch"
Ensure feature extraction matches model input (25 dimensions):
```python
# master_app.py line 37-39
assert features.shape == (25,), f"Expected (25,) got {features.shape}"
```

### "No CUDA device, using CPU (slow)"
Install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 📚 Model Architecture

### Mixture-of-Experts Network
```python
class MasteringBrain(nn.Module):
    - 4 GenreExpert networks (each: 25 → 64 → 32 → 6)
    - 1 Gating network (25 → 16 → 4, softmax output)
    - Blends expert outputs using gating weights
    - Final output: 6 DSP parameters
```

### Training Details
- **Optimizer:** Adam (lr=0.003)
- **Loss Function:** MSELoss (frequency response matching)
- **Epochs:** 2,500
- **Batch Size:** Full dataset (no batching)
- **Regularization:** None (add L2 for production)

---

## 🔐 Security Notes

**Current Security Level:** Development Only

For production deployment, add:
- ✅ User authentication (JWT tokens)
- ✅ Rate limiting (prevent abuse)
- ✅ Input validation (file size, format checks)
- ✅ HTTPS/SSL encryption
- ✅ CORS configuration

See `ROADMAP.md` Tier 4 for detailed security implementation.

---

## 📊 Future Development

Complete roadmap available in [ROADMAP.md](ROADMAP.md).

### Tier 1: Polish & Engagement
- Metrics dashboard
- A/B comparison mode
- Reference track matching

### Tier 2: Differentiation
- Multiband compression visualization
- Style transfer mastering
- Export to multiple formats

### Tier 3: Advanced AI
- Vocal enhancement expert
- Real-time mixing assistant
- Loudness wars detector

### Tier 4: Business & Scale
- Authentication system
- Freemium SaaS model with Stripe payments
- DAW plugin API
- Admin dashboard

---

## 📄 License

MIT License - Feel free to use, modify, and distribute.

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] Add GPU support optimization
- [ ] Improve genre classification accuracy
- [ ] Add more DSP parameters to model
- [ ] Better vocal enhancement
- [ ] Documentation improvements

---

## 📞 Support

For questions or issues:
1. Check [ROADMAP.md](ROADMAP.md) for planned features
2. Review troubleshooting section above
3. Check issues on GitHub

---

## 🎉 Credits

Built with:
- **PyTorch** - ML framework
- **Librosa** - Audio analysis
- **Pedalboard** - DSP processing
- **FastAPI** - Web backend
- **Tailwind CSS** - UI styling

---

## 📈 Deployment

### Local Machine
```bash
python server.py
```

### Docker
```dockerfile
FROM python:3.13
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "server.py"]
```

### Cloud (AWS/Google Cloud)
- Push to GitHub
- Use GitHub Actions for CI/CD
- Deploy to AWS Lambda / Google Cloud Run
- Set up PostgreSQL for databases (Tier 4+)

---

## 📅 Roadmap Timeline

- **v1.0** (Current) - MVP: Basic mastering working
- **v1.1** - Tier 1: Professional polish (2-3 weeks)
- **v2.0** - Tier 2 + 3: Advanced features (4-6 weeks)
- **v3.0** - Tier 4: SaaS monetization (2-3 weeks)
- **v3.5+** - Expansion: More genres, advanced AI

---

**Made with ❤️ by Stubborn Master Team**  
**Last Updated:** July 12, 2026
