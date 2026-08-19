# 🎵 Stubborn Master - AI Mixing & Mastering System
## Enhancement & Feature Roadmap

**Current Version:** v1.0 (MVP - Core mastering working)  
**Last Updated:** 2026-07-12  
**Status:** ✅ Production Ready (Basic Features)

### Current Implementation Audit (2026-08-15)
- **Tier 1.0 MVP:** ✅ Implemented: PyTorch expert routing, genre visualization, upload/download, original/mastered playback, and the DSP mastering chain.
- **Tier 1.1 Metrics Dashboard:** ✅ Implemented: before/after loudness, dynamics, headroom, frequency balance, and LRA.
- **Tier 1.2 A/B Comparison:** ✅ Implemented: original/mastered waveforms, playback controls, and 8-second A/B switching.
- **Tier 1.3 Genre Override:** ✅ Implemented: auto, forced expert, custom blend, and preset EQ override.
- **Tier 1.4 Batch Processing:** ✅ Implemented: up to 10 sequential tracks with ZIP download.
- **Tier 1.5 Presets + History:** ✅ Implemented: SQLite preset storage and history API.
- **Tier 2.1 Reference Track Matching:** ✅ Implemented: reference profile extraction, bounded EQ/loudness matching, API endpoint, and UI workflow.
- **Tier 2.2 Compression Visualization:** ✅ Implemented: per-band reduction analysis returned by the API and rendered in the UI.
- **Tier 2.3 User Feedback:** ✅ Implemented: 1-5 ratings and comments stored in SQLite with a feedback API.
- **Tier 2.4 Export Options:** 🟡 Implemented for WAV 16/24-bit, FLAC, and Mid-Side WAV. MP3 requires an external encoder (`ffmpeg` or `pydub`) that is not installed in this environment.
- **Tier 2.5 Retrain Pipeline:** ✅ Implemented as an explicit `retrain_from_feedback.py` operator script using positive-feedback records; it is not run automatically by the web server.
- **Tier 3.1 Vocal Enhancement:** 🟡 Implemented with confidence-guided vocal presence, warmth, de-essing, and limiting; a trained vocal model still requires paired vocal data.
- **Tier 3.2 Style Transfer:** ✅ Implemented with reusable style signatures and style-mastering API/UI controls.
- **Tier 3.3 Loudness Wars Detector:** ✅ Implemented with LUFS, crest-factor, and actionable safety warnings.
- **Tier 3.4 Mixing Assistant:** ✅ Implemented with stem-role suggestions, panning, effects, and phase guidance.
- **Tier 4.1 Authentication:** ✅ Implemented with PBKDF2 password hashing and signed expiring bearer tokens.
- **Tier 4.2 Freemium/Credits:** ✅ Implemented with free-tier monthly quotas, local pro/studio activation, and usage tracking.
- **Tier 4.3 Stripe Payments:** 🟡 Credential-gated integration point implemented; live checkout requires Stripe secret and price IDs.
- **Tier 4.4 DAW/Remote API:** ✅ Implemented as authenticated multipart remote mastering endpoint.
- **Tier 4.5 Admin Analytics:** ✅ Implemented with protected admin stats/users endpoints and `admin.html`.
- **Training corpus expansion:** ✅ 45-track matrix rebuilt from the original local WAVs plus 16 individually downloaded FMA CC-BY/CC-BY-SA tracks, with explicit expert-family routing supervision.

---

## 📋 Project Overview

### Current Capabilities ✅
- **ML-Based Mastering:** Trains on 4-genre dataset (HipHop, EDM, Acoustic, Metal)
- **Mixture-of-Experts Architecture:** Routes processing per-genre
- **Web Interface:** Simple upload/download interface
- **FastAPI Backend:** Handles file processing
- **DSP Chain:** EQ (3 bands) + Limiter + Loudness normalization (-14 LUFS)
- **Expert Routing Visualization:** Shows which genre expert was selected

### Architecture Stack
```
Frontend: HTML/Tailwind CSS (Simple UI)
Backend: FastAPI (Python)
ML Model: PyTorch (4 experts + gating network)
DSP: Pedalboard (Audio processing)
Audio Analysis: librosa, soundfile, pyloudnorm
ML Framework: scikit-learn (preprocessing)
Deployment: Local/Cloud-ready
```

---

# 🎯 TIER 1: HIGH-PRIORITY FEATURES
## Timeline: 3-4 days | Difficulty: Easy-Medium

These are foundational features that make the system more professional and useful.

### 1.1 📊 Audio Quality Metrics Dashboard
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐⭐ (Critical)  
**Effort:** 1-2 days

**Description:**
Display comprehensive before/after metrics so users understand what changed.

**Implementation Details:**
```
Features to Display:
- Loudness (LUFS): -18.9 LUFS → -14.0 LUFS (+4.9 dB)
- Dynamic Range: Calculate RMS, peak, CREST factor
- Frequency Balance: Show average gain per band (Low/Mid/High)
- Peak Level: -0.3 dB (detect clipping)
- Headroom: Show if track is safe for distribution
- Loudness Range (LRA): Variation in loudness over time

Backend (master_app.py):
- Import: scipy.signal, soundfile (already have)
- Calculate metrics for original and mastered
- Return as JSON

Frontend (index.html):
- Add new section "Mastering Metrics"
- Show before/after comparison table
- Color code: Red (bad) → Yellow (ok) → Green (good)
```

**New Dependencies:**
- None (scipy already imported through dependencies)

**Estimated Lines of Code:**
- Backend: ~80 lines
- Frontend: ~120 lines

---

### 1.2 🎚️ A/B Comparison Mode
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐⭐ (Critical)  
**Effort:** 1-2 days

**Description:**
Side-by-side waveform visualization + toggle audio playback between original/mastered.

**Implementation Details:**
```
Frontend Changes:
- Add Canvas element for waveform visualization
- Use WaveSurfer.js library (HTML5 audio visualization)
- Two waveforms: Original (top) | Mastered (bottom)
- Synchronized playback between both

Playback Controls:
[Play Both] [Play Original] [Play Mastered]
[Sync Position] [A/B Toggle Every 8 Seconds]

Backend (no changes needed):
- Already serving both raw_ and mastered_ files
```

**New Dependencies:**
- WaveSurfer.js (CDN link)

**Estimated Lines of Code:**
- Frontend: ~200 lines (HTML + JavaScript)
- Backend: 0 lines (reuse existing)

**Note:** Audio playback already works; just need visualization layer.

---

### 1.3 🎛️ Genre/Style Selection Override
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐ (High)  
**Effort:** 1 day

**Description:**
Let users manually select which expert to use, or blend multiple experts.

**Implementation Details:**
```
Frontend Changes:
- Add radio buttons/buttons below upload area:
  ☐ Auto-Detect (Current)
  ☐ Force HipHop
  ☐ Force EDM
  ☐ Force Acoustic
  ☐ Force Metal
  ☐ Custom Blend (Show sliders for each expert)

Backend (server.py):
- Add parameter: ?genre=hiphop or ?blend=0.5,0.25,0.15,0.1
- Modify run_production_master() to accept manual routing

Logic:
if manual_genre_selected:
    use_that_expert_only = True
    ratios = [0, 0, 0, 0]  # Zero out others
    ratios[genre_index] = 1.0  # 100% to selected expert
else:
    use_gating_network_automatically()  # Current behavior
```

**New Dependencies:**
- None

**Estimated Lines of Code:**
- Frontend: ~80 lines
- Backend: ~40 lines

---

### 1.4 📦 Batch Processing
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐ (High)  
**Effort:** 1-2 days

**Description:**
Upload 5-10 tracks at once; process all automatically; download as ZIP.

**Implementation Details:**
```
Frontend Changes:
- Modify file input to accept multiple files: accept="*.wav, *.mp3"
- Add progress bar: "3/5 files processed..."
- After completion, show [Download All as ZIP]

Backend (server.py):
- Modify /api/master endpoint to accept multiple files
- Process sequentially (don't overload server)
- Create ZIP file with all results
- Add new endpoint: /api/download-batch/{batch_id}

Pseudocode:
@app.post("/api/master-batch")
def master_batch(files: List[UploadFile]):
    batch_id = generate_unique_id()
    results = []
    for file in files:
        mastered = run_production_master(file)
        results.append(mastered)
        save_to_batch_folder(batch_id, mastered)
    return {batch_id, progress: len(results)/len(files)}
```

**New Dependencies:**
- Python zipfile module (built-in)

**Estimated Lines of Code:**
- Frontend: ~150 lines
- Backend: ~100 lines

---

### 1.5 💾 Preset Library + History
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 1-2 days

**Description:**
Save mastering settings as presets; show history of processed tracks.

**Implementation Details:**
```
Frontend:
- Add "Save Preset" button after mastering
- Popup: "Preset Name: [____________]"
- Show "My Presets" dropdown list

Backend (server.py):
- Add SQLite database (simple, no extra setup needed)
- Table: presets (id, name, user, eq_low, eq_mid, eq_high, created_at)
- Table: history (id, user, filename, genre_detected, date)

API Endpoints:
GET /api/presets - List all user presets
POST /api/presets - Save new preset
GET /api/history - Show recent processed tracks
POST /api/master?preset_id=5 - Apply preset to new track

Database Schema:
CREATE TABLE presets (
    id INTEGER PRIMARY KEY,
    name TEXT,
    user TEXT,
    eq_low FLOAT,
    eq_mid FLOAT,
    eq_high FLOAT,
    created_at TIMESTAMP
);

CREATE TABLE history (
    id INTEGER PRIMARY KEY,
    user TEXT,
    filename TEXT,
    genre_routing TEXT,  -- JSON: {hiphop: 0.5, edm: 0.2, ...}
    date TIMESTAMP
);
```

**New Dependencies:**
- sqlite3 (built-in Python)

**Estimated Lines of Code:**
- Frontend: ~180 lines
- Backend: ~120 lines

**Note:** Requires basic user authentication (optional for v1, add in Tier 4)

---

## Summary: Tier 1
- **Total Implementation Time:** 3-4 days
- **Total New Lines of Code:** ~1,100 lines
- **Skill Level Required:** Intermediate (HTML/JS + Python)
- **Result:** Professional-grade mastering tool comparable to paid software

---

---

# 🎯 TIER 2: DIFFERENTIATION FEATURES
## Timeline: 4-6 days | Difficulty: Medium

These are unique features that differentiate from free tools and justify paid tier.

### 2.1 🎵 Reference Track Matching
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐⭐ (CRITICAL - Highest ROI)  
**Effort:** 2-3 days

**Description:**
Upload a professional song → system analyzes its loudness/EQ profile → masters your track to match it.

**Implementation Details:**
```
UI Changes:
- Add section: "Or Master to Match a Reference Track"
- Input 1: Upload reference track (e.g., "Levitating - Dua Lipa.mp3")
- Input 2: Upload your unmastered track
- Button: "Match to Reference"

Backend (new file: reference_matching.py):
def extract_reference_profile(reference_audio_path, sr):
    """
    Analyze professional track to get its 'signature'
    Returns: (loudness_target, eq_profile_per_band)
    """
    y, sr = sf.read(reference_audio_path)
    
    # Extract frequency profile
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=20)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    avg_spectrum = np.mean(mel_db, axis=1)
    
    # Get loudness
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(y)
    
    # Get dynamic range (CREST factor)
    rms = np.sqrt(np.mean(y**2))
    peak = np.max(np.abs(y))
    crest = peak / rms
    
    return {
        'loudness_lufs': loudness,
        'spectrum': avg_spectrum.tolist(),
        'crest_factor': crest
    }

def apply_reference_profile(audio, sr, reference_profile):
    """
    Apply reference profile EQ to user's audio
    """
    # Calculate difference between user's spectrum and reference
    user_mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=20)
    user_db = librosa.power_to_db(user_mel, ref=np.max)
    user_spectrum = np.mean(user_db, axis=1)
    
    # Calculate per-band gain needed
    spectrum_diff = reference_profile['spectrum'] - user_spectrum
    
    # Map to 3 EQ bands
    low_gain = np.mean(spectrum_diff[0:4])   # Low frequencies
    mid_gain = np.mean(spectrum_diff[4:12])  # Mid frequencies
    high_gain = np.mean(spectrum_diff[12:]) # High frequencies
    
    # Apply EQ
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=100.0, gain_db=low_gain),
        PeakFilter(cutoff_frequency_hz=2500.0, gain_db=mid_gain),
        HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=high_gain),
    ])
    
    mastered = board(audio, sr)
    
    # Normalize to reference loudness
    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(mastered)
    gain_needed = reference_profile['loudness_lufs'] - current_lufs
    
    final_board = Pedalboard([
        Gain(gain_db=gain_needed),
        Limiter(threshold_db=-0.5)
    ])
    
    return final_board(mastered, sr)

# In server.py
@app.post("/api/master-to-reference")
async def master_to_reference(reference: UploadFile, user_track: UploadFile):
    ref_path = save_upload(reference)
    track_path = save_upload(user_track)
    
    # Extract reference profile
    ref_profile = extract_reference_profile(ref_path, 22050)
    
    # Load user audio
    audio, sr = sf.read(track_path)
    
    # Apply reference matching
    mastered = apply_reference_profile(audio, sr, ref_profile)
    
    # Save result
    output_path = f"web_storage/matched_{user_track.filename}"
    sf.write(output_path, mastered, sr)
    
    return {
        "reference_loudness": ref_profile['loudness_lufs'],
        "matched_file": f"/api/download/matched_{user_track.filename}"
    }
```

**Frontend Changes:**
```html
<div class="mt-8 p-6 bg-slate-800 rounded-lg">
    <h3>Or Master to Match a Reference Track</h3>
    <p class="text-sm text-slate-400 mb-4">Upload a professional song you want to sound like</p>
    
    <input type="file" id="reference" accept=".wav,.mp3" placeholder="Reference Track">
    <input type="file" id="user-track" accept=".wav,.mp3" placeholder="Your Track">
    
    <button onclick="masterToReference()" class="mt-4">Match to Reference</button>
</div>
```

**New Dependencies:**
- None (all already imported)

**Estimated Lines of Code:**
- Backend: ~150 lines
- Frontend: ~100 lines

**Wow Factor:** ⭐⭐⭐⭐⭐ Users will love this feature

---

### 2.2 📈 Multiband Compression Visualization
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐⭐ (High)  
**Effort:** 1-2 days

**Description:**
Show frequency-dependent compression happening in real-time as bars/graph.

**Implementation Details:**
```
Visualization Concept:
┌─────────────────────────────────────┐
│ Multiband Compression Activity      │
├─────────────────────────────────────┤
│ Bass (0-250Hz):    ▓▓▓░░░ (3dB)     │
│ Mids (250-2kHz):   ▓░░░░░ (1dB)     │
│ Highs (2k-20kHz):  ▓▓░░░░ (2dB)     │
└─────────────────────────────────────┘

Backend (in master_app.py):
- Extract frequency bands from audio
- Measure compression amount per band
- Return as JSON for visualization

def measure_compression_per_band(audio_before, audio_after, sr):
    """
    Analyze how much compression happened per frequency band
    """
    # Convert to frequency domain
    spec_before = np.abs(librosa.stft(audio_before))
    spec_after = np.abs(librosa.stft(audio_after))
    
    # Convert to dB
    spec_before_db = librosa.power_to_db(spec_before)
    spec_after_db = librosa.power_to_db(spec_after)
    
    # Calculate reduction per bin
    reduction = spec_before_db - spec_after_db
    
    # Group by frequency bands
    low_reduction = np.mean(reduction[0:64])     # ~0-250 Hz
    mid_reduction = np.mean(reduction[64:512])   # ~250 Hz - 2 kHz
    high_reduction = np.mean(reduction[512:])    # ~2 kHz - 20 kHz
    
    return {
        'low': max(0, low_reduction),
        'mid': max(0, mid_reduction),
        'high': max(0, high_reduction)
    }
```

**Frontend Changes:**
- Add Chart.js library (CDN)
- Draw animated bars showing compression per band

**New Dependencies:**
- Chart.js (CDN)

**Estimated Lines of Code:**
- Backend: ~80 lines
- Frontend: ~120 lines

---

### 2.3 📣 User Feedback System
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 1 day

**Description:**
Collect thumbs up/down + comments on mastered tracks to improve model.

**Implementation Details:**
```
Frontend UI:
After mastering completes:
┌──────────────────────────────┐
│ What do you think?           │
│ [👍 Great] [👎 Needs Work]  │
│ Feedback: [____________...]  │
│ [ Submit Feedback ]          │
└──────────────────────────────┘

Backend (database):
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY,
    track_id TEXT,
    rating INT (1 = bad, 5 = great),
    feedback_text TEXT,
    genre_detected TEXT,
    timestamp TIMESTAMP
);

API:
POST /api/feedback
{
    track_id: "mastered_Animal_UnmasteredWAV.wav",
    rating: 5,
    comment: "Too bright, reduce highs",
    genre: "hiphop"
}
```

**New Dependencies:**
- sqlite3 (built-in)

**Estimated Lines of Code:**
- Backend: ~60 lines
- Frontend: ~80 lines

---

### 2.4 💾 Export Options
**Status:** 🟡 Implemented (2026-08-15; MP3 requires external encoder)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 1-2 days

**Description:**
Download in multiple formats (WAV 24-bit, MP3 320kbps, Stem files, Mid-Side).

**Implementation Details:**
```
Frontend:
After mastering, show dropdown:
[Download As ▼]
├─ WAV 24-bit Stereo (Highest Quality) - 150 MB
├─ WAV 16-bit Stereo (Standard) - 75 MB
├─ MP3 320kbps (Streaming) - 15 MB
├─ FLAC (Lossless Compressed) - 60 MB
└─ Mid-Side Format (Pro Tools) - 75 MB

Backend (new function: export_formats.py):
from pydub import AudioSegment
from scipy.io import wavfile

def convert_to_mp3(wav_path, output_path, bitrate="320k"):
    audio = AudioSegment.from_wav(wav_path)
    audio.export(output_path, format="mp3", bitrate=bitrate)

def convert_to_flac(wav_path, output_path):
    # Use scipy + librosa
    y, sr = sf.read(wav_path)
    import soundfile as sf
    sf.write(output_path, y, sr, format='FLAC')

def convert_mid_side(stereo_audio, sr):
    """
    Convert stereo to Mid-Side (useful for pro mixing)
    Mid = (Left + Right) / 2
    Side = (Left - Right) / 2
    """
    if len(stereo_audio.shape) == 2:
        left, right = stereo_audio[:, 0], stereo_audio[:, 1]
        mid = (left + right) / 2
        side = (left - right) / 2
        return np.column_stack([mid, side])
    return stereo_audio

# API Endpoint
@app.get("/api/download/{filename}?format=mp3")
async def download_with_format(filename: str, format: str = "wav"):
    source_path = f"web_storage/{filename}"
    
    if format == "mp3":
        output_path = f"web_storage/exports/{filename.replace('.wav', '.mp3')}"
        convert_to_mp3(source_path, output_path)
    elif format == "flac":
        output_path = f"web_storage/exports/{filename.replace('.wav', '.flac')}"
        convert_to_flac(source_path, output_path)
    elif format == "mid-side":
        # Special handling for Mid-Side
        output_path = f"web_storage/exports/{filename.replace('.wav', '_MS.wav')}"
        y, sr = sf.read(source_path)
        ms_audio = convert_mid_side(y, sr)
        sf.write(output_path, ms_audio, sr)
    
    return FileResponse(output_path)
```

**New Dependencies:**
- pydub (for MP3 conversion)
- (FLAC support in scipy/soundfile)

**Estimated Lines of Code:**
- Backend: ~120 lines
- Frontend: ~80 lines

---

### 2.5 🔄 Retrain Pipeline (Monthly)
**Status:** ✅ Implemented (2026-08-15; manual operator run)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 1-2 days

**Description:**
Use collected user feedback to improve model monthly.

**Implementation Details:**
```
Concept:
1. Collect all user feedback + mastered tracks
2. Monthly: Run retraining script
3. If new model is better, deploy it
4. Keep old model as backup

Script: retrain_from_feedback.py
from datetime import datetime, timedelta

def get_feedback_this_month():
    """Query all feedback from past 30 days"""
    db = sqlite3.connect('app.db')
    cursor = db.cursor()
    
    thirty_days_ago = datetime.now() - timedelta(days=30)
    
    cursor.execute('''
        SELECT track_id, rating, feedback_text, genre_detected 
        FROM feedback 
        WHERE timestamp > ?
    ''', (thirty_days_ago,))
    
    return cursor.fetchall()

def filter_high_quality_examples():
    """
    Get only the feedback where users rated 4-5 stars
    These are examples of good mastering
    """
    feedback = get_feedback_this_month()
    good_examples = [f for f in feedback if f[1] >= 4]
    return good_examples

def create_new_training_set():
    """
    Combine original training data + user-approved mastered examples
    This teaches the model what real users like
    """
    # Load original dataset
    X_original = np.load('X_dataset.npy')
    Y_original = np.load('Y_dataset.npy')
    
    # Extract features from user's good mastered tracks
    good_examples = filter_high_quality_examples()
    X_user = []
    Y_user = []
    
    for track_id, rating, _, genre in good_examples:
        # Load actual audio file
        # Extract features
        # Add to training set
        pass
    
    # Combine datasets
    X_combined = np.vstack([X_original, X_user])
    Y_combined = np.vstack([Y_original, Y_user])
    
    return X_combined, Y_combined

def retrain_model():
    """Run monthly retraining"""
    X, Y = create_new_training_set()
    
    # Train new model
    model = MasteringBrain()
    optimizer = optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.MSELoss()
    
    # Training loop (1000 epochs)
    for epoch in range(1000):
        # ... training code ...
        pass
    
    # Save with timestamp
    timestamp = datetime.now().strftime("%Y%m%d")
    torch.save(model.state_dict(), f"mastering_brain_{timestamp}.pth")
    
    # Update main model
    torch.save(model.state_dict(), "mastering_brain.pth")
    
    print(f"Model retrained on {len(X)} examples (includes {len(X_user)} user feedback)")

# Cron job (use APScheduler)
from apscheduler.schedulers.background import BackgroundScheduler

scheduler = BackgroundScheduler()
scheduler.add_job(retrain_model, 'cron', day=1, hour=2)  # 1st of month, 2 AM
scheduler.start()
```

**New Dependencies:**
- APScheduler (for scheduling)

**Estimated Lines of Code:**
- Backend: ~150 lines

---

## Summary: Tier 2
- **Total Implementation Time:** 4-6 days
- **Total New Lines of Code:** ~800 lines
- **Skill Level Required:** Intermediate-Advanced
- **Result:** Professional features that justify paid tier; unique vs competitors

---

---

# 🎯 TIER 3: ADVANCED AI FEATURES
## Timeline: 5-7 days | Difficulty: Advanced

Bleeding-edge AI features that create real competitive moat.

### 3.1 🎤 Vocal Enhancement Expert
**Status:** 🟡 Implemented (2026-08-15; heuristic until paired vocal data exists)  
**Priority:** ⭐⭐⭐⭐⭐ (CRITICAL)  
**Effort:** 2-3 days

**Description:**
New neural network specifically trained to enhance vocal clarity, presence, and de-esser effects.

**Implementation Details:**
```
Architecture:
- New expert model specifically for vocals (separate from mastering experts)
- Trained on vocal-heavy tracks with target: clearer, more present vocals
- Applied AFTER main mastering chain

Training Data:
- Low quality vocal samples → High quality reference vocals
- Learn: How to add presence, reduce sibilance, improve clarity

New Model File: vocal_enhancement_model.py

class VocalEnhancementExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(25, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 6)  # 6 outputs: presence boost, de-esser, clarity, warmth, etc
        )
    
    def forward(self, x):
        return self.net(x)

Usage in master_app.py:
1. After main mastering, check if track has strong vocals
2. If yes, run vocal_enhancement_model
3. Output controls: presence, sibilance reduction, clarity boost
4. Apply using new DSP filters

DSP for Vocal Enhancement:
- Presence: Boost ~3-5kHz (where presence lives)
- De-esser: Reduce ~7-10kHz (sibilance)
- Clarity: Linear phase EQ boost ~10kHz
- Warmth: Subtle bass boost ~200Hz
```

**New Files:**
- `vocal_enhancement_model.py` (~150 lines)
- `vocal_enhancement_brain.pth` (trained weights)
- `build_vocal_dataset.py` (~200 lines)
- `train_vocal_expert.py` (~300 lines)

**Backend Changes:**
- Modify `master_app.py` to optionally apply vocal enhancement
- Add checkbox in UI: "Enhance Vocals?"

**Estimated Lines of Code:**
- New model: ~150 lines
- Training script: ~300 lines
- Integration: ~100 lines
- Total: ~550 lines

**Wow Factor:** ⭐⭐⭐⭐⭐ Vocals are 70% of song quality

---

### 3.2 🎨 Mastering Style Transfer
**Status:** ✅ Implemented (2026-08-15; reusable style signatures)  
**Priority:** ⭐⭐⭐⭐⭐ (CRITICAL - Viral Potential)  
**Effort:** 2-3 days

**Description:**
"Master my song in the style of Taylor Swift / Skrillex / Kendrick Lamar"

**Implementation Details:**
```
Concept:
- Build database of mastering "signatures" from famous artists
- Learn their characteristic EQ, compression, loudness
- Apply that signature to user's track

Database of Signatures:
artist_signatures = {
    "Taylor Swift": {
        "loudness": -9.5,  # Bright, loud
        "low_boost": +2.0,
        "mid_presence": +4.0,
        "high_sparkle": +3.5,
        "compression_ratio": 2.5,
        "character": "Bright, clear, present"
    },
    "Skrillex": {
        "loudness": -8.0,  # VERY loud (EDM)
        "low_boost": +6.0,  # Heavy bass
        "mid_presence": 0,
        "high_sparkle": +2.0,
        "compression_ratio": 4.0,
        "character": "Heavy bass, compressed"
    },
    "Kendrick Lamar": {
        "loudness": -10.0,  # Hip-hop standard
        "low_boost": +3.5,
        "mid_presence": +1.5,
        "high_sparkle": -1.0,
        "compression_ratio": 2.0,
        "character": "Punchy, warm, intimate"
    },
    ...
}

Implementation:
1. User selects artist/style
2. Get signature from database
3. Map user's track to that signature
4. Apply DSP parameters

@app.post("/api/master-in-style")
async def master_in_style(file: UploadFile, style: str):
    # style = "Taylor Swift" or "Skrillex" etc
    
    signature = artist_signatures[style]
    audio, sr = sf.read(...)
    
    # Apply signature's EQ profile
    board = Pedalboard([
        PeakFilter(cutoff_frequency_hz=100, gain_db=signature['low_boost']),
        PeakFilter(cutoff_frequency_hz=2500, gain_db=signature['mid_presence']),
        HighShelfFilter(cutoff_frequency_hz=9000, gain_db=signature['high_sparkle']),
    ])
    
    mastered = board(audio, sr)
    
    # Normalize to target loudness
    meter = pyln.Meter(sr)
    current = meter.integrated_loudness(mastered)
    gain_needed = signature['loudness'] - current
    
    final = Pedalboard([
        Gain(gain_db=gain_needed),
        Limiter(threshold_db=-0.3)
    ])(mastered, sr)
    
    return final
```

**Frontend:**
```html
<h3>Master in the Style of...</h3>
<select id="style-select">
    <option value="">Auto-Detect</option>
    <option value="taylor_swift">Taylor Swift (Bright & Clear)</option>
    <option value="skrillex">Skrillex (Heavy Bass)</option>
    <option value="kendrick">Kendrick Lamar (Warm Hip-Hop)</option>
    <option value="weeknd">The Weeknd (Synthy, Wide)</option>
    <option value="billie">Billie Eilish (Intimate, Compressed)</option>
    <option value="drake">Drake (Smooth Hip-Hop)</option>
</select>
```

**New Files:**
- `artist_signatures.json` (~50 KB)
- New backend: ~100 lines

**Estimated Lines of Code:**
- Backend: ~100 lines
- Frontend: ~80 lines
- Config: ~200 lines
- Total: ~380 lines

**Wow Factor:** ⭐⭐⭐⭐⭐ VIRAL POTENTIAL - Users will share "I mastered like Taylor Swift"

---

### 3.3 ⚠️ Loudness Wars Detector
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 1 day

**Description:**
Warn users if track is being over-compressed; recommend safer loudness levels.

**Implementation Details:**
```
Concept:
- Analyze final mastered track
- Check if it's dangerously loud
- Alert user with recommendations

Indicators of Over-Compression:
1. LUFS too loud (-7 dB or above)
2. Low dynamic range (CREST factor < 3)
3. High peak-to-RMS ratio (clipping risk)
4. Pumping artifacts (compression audible)

Warnings:
GREEN   (-14 to -11 LUFS): Good for streaming (Spotify, Apple Music)
YELLOW  (-11 to -8 LUFS): Loud but acceptable
RED     (> -8 LUFS): Risk of loudness wars; may have artifacts

Implementation:

def detect_loudness_wars(audio, sr):
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    
    # Calculate dynamic range
    rms = np.sqrt(np.mean(audio**2))
    peak = np.max(np.abs(audio))
    crest_factor = peak / rms if rms > 0 else 0
    
    # Analyze for pumping artifacts
    # (look for regular amplitude modulation patterns)
    
    warnings = []
    
    if loudness > -8:
        warnings.append({
            'type': 'LOUDNESS_TOO_HIGH',
            'level': 'RED',
            'message': f'⚠️ Track is {loudness:.1f} LUFS - risk of distortion',
            'recommendation': 'Reduce to -10 to -11 LUFS for safety'
        })
    elif loudness > -11:
        warnings.append({
            'type': 'LOUDNESS_HIGH',
            'level': 'YELLOW',
            'message': f'Track is {loudness:.1f} LUFS - loud but acceptable',
            'recommendation': 'OK for streaming, but consider -12 LUFS for better quality'
        })
    
    if crest_factor < 3:
        warnings.append({
            'type': 'LOW_DYNAMIC_RANGE',
            'level': 'YELLOW',
            'message': f'Dynamic range is very low (Crest: {crest_factor:.1f})',
            'recommendation': 'Music may sound fatiguing; add dynamic range'
        })
    
    return {
        'loudness': loudness,
        'crest_factor': crest_factor,
        'warnings': warnings,
        'safe': len(warnings) == 0
    }

# In master_app.py, after mastering:
quality_check = detect_loudness_wars(final_audio, sr)

if not quality_check['safe']:
    return {
        'mastered_file': output_path,
        'warnings': quality_check['warnings'],
        'quality_score': quality_check
    }
```

**Frontend:**
```html
<div id="quality-alert" style="display:none">
    <div class="alert alert-yellow" id="warning-message"></div>
    <button onclick="reduceLoudness()">Fix It (Reduce to Safe Level)</button>
    <button onclick="ignoreWarning()">Use Anyway</button>
</div>
```

**Estimated Lines of Code:**
- Backend: ~80 lines
- Frontend: ~60 lines
- Total: ~140 lines

---

### 3.4 🎛️ Real-Time Mixing Assistant
**Status:** ✅ Implemented (2026-08-15; upload-time stem advice)  
**Priority:** ⭐⭐⭐ (Medium)  
**Effort:** 2-3 days

**Description:**
Users upload MIDI + individual stems → system suggests mixing levels, panning, effects.

**Implementation Details:**
```
Not as critical for mastering tool (mixing is separate step)
Could be implemented as companion feature

Use Case:
Producer: "I have drums, vocals, bass, guitars. How do I mix them?"
System: "Based on analysis, try:
  - Drums: -6 dB (main reference level)
  - Vocals: -2 dB (lead element)
  - Bass: -5 dB (in mono for phase protection)
  - Guitars: -8 dB (supporting element)
  - Add Reverb to Vocals: 2.5 sec decay, 30% wet"

Implementation would require:
- Music Information Retrieval (MIR) model to analyze stems
- Genre-specific mixing templates
- Phase coherence checking (for frequency alignment)
- Interactive UI for mixing adjustments

This is lower priority than other features.
```

**Estimated Lines of Code:**
- Backend: ~200 lines
- Frontend: ~150 lines
- Total: ~350 lines

---

## Summary: Tier 3
- **Total Implementation Time:** 5-7 days
- **Total New Lines of Code:** ~1,500 lines
- **Skill Level Required:** Advanced (ML + DSP)
- **Result:** Unique AI capabilities that competitors don't have

---

---

# 🎯 TIER 4: BUSINESS & MONETIZATION
## Timeline: 3-5 days | Difficulty: Medium-Advanced

Deployment, authentication, payment processing, scaling.

### 4.1 🔑 Authentication System
**Status:** ✅ Implemented (2026-08-15; local PBKDF2/HMAC tokens)  
**Priority:** ⭐⭐⭐⭐ (Required for monetization)  
**Effort:** 1-2 days

**Description:**
User accounts, login, email verification, password reset.

**Implementation Details:**
```
Tech Stack:
- Database: PostgreSQL (or SQLite for small scale)
- Auth Library: Python-Jose + PyJWT (JSON Web Tokens)
- Password Hashing: bcrypt
- Email: SendGrid or AWS SES

Database Schema:
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email VARCHAR UNIQUE NOT NULL,
    password_hash VARCHAR NOT NULL,
    created_at TIMESTAMP,
    email_verified BOOLEAN,
    tier VARCHAR DEFAULT 'free'  -- free, pro, studio
);

CREATE TABLE api_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    key VARCHAR UNIQUE,
    created_at TIMESTAMP
);

Backend (auth.py):
```python
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer
import bcrypt
import jwt
from datetime import datetime, timedelta

security = HTTPBearer()
SECRET_KEY = "your-secret-key-here"

def hash_password(password: str):
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

def verify_password(password: str, hash: str):
    return bcrypt.checkpw(password.encode(), hash.encode())

def create_access_token(user_id: int):
    payload = {
        'user_id': user_id,
        'exp': datetime.utcnow() + timedelta(days=7)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm='HS256')

def verify_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=['HS256'])
        return payload['user_id']
    except:
        raise HTTPException(status_code=401, detail="Invalid token")

@app.post("/api/auth/register")
async def register(email: str, password: str):
    # Check if user exists
    if user_exists(email):
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Create user
    user_id = create_user(email, hash_password(password))
    token = create_access_token(user_id)
    
    return {'token': token, 'user_id': user_id}

@app.post("/api/auth/login")
async def login(email: str, password: str):
    user = get_user_by_email(email)
    if not user or not verify_password(password, user['password_hash']):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = create_access_token(user['id'])
    return {'token': token, 'user_id': user['id']}

# Protected endpoint example
@app.post("/api/master")
async def master_audio(file: UploadFile, token: str = Depends(security)):
    user_id = verify_token(token)
    # ... process file ...
```

**Frontend:**
```html
<div id="auth-modal">
    <input type="email" id="email" placeholder="Email">
    <input type="password" id="password" placeholder="Password">
    <button onclick="register()">Sign Up</button>
    <button onclick="login()">Log In</button>
</div>

<script>
async function register() {
    const email = document.getElementById('email').value;
    const password = document.getElementById('password').value;
    
    const res = await fetch('/api/auth/register', {
        method: 'POST',
        body: JSON.stringify({email, password})
    });
    
    const data = await res.json();
    localStorage.setItem('token', data.token);
    // Redirect to app
}

async function masterAudio(file) {
    const token = localStorage.getItem('token');
    
    const fd = new FormData();
    fd.append('file', file);
    
    const res = await fetch('/api/master', {
        method: 'POST',
        body: fd,
        headers: {
            'Authorization': `Bearer ${token}`
        }
    });
}
</script>
```

**Estimated Lines of Code:**
- Backend: ~200 lines
- Frontend: ~150 lines
- Total: ~350 lines

---

### 4.2 💳 Freemium Model & Credits System
**Status:** ✅ Implemented (2026-08-15; free quota and local tier activation)  
**Priority:** ⭐⭐⭐⭐⭐ (Revenue Driver)  
**Effort:** 1-2 days

**Description:**
Tier system: Free (3 tracks/month), Pro ($5/month, unlimited), Studio ($25/month).

**Implementation Details:**
```
Tier Structure:
FREE:
- 3 tracks/month
- MP3 download only
- Standard genres
- Ad-supported

PRO ($4.99/month):
- Unlimited tracks
- WAV 24-bit download
- Custom genre blending
- A/B comparison
- No ads

STUDIO ($24.99/month):
- Everything in Pro
- API access
- Reference track matching
- Stem export
- Priority support
- Email support

Database:
CREATE TABLE subscriptions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    tier VARCHAR,
    status VARCHAR (active, cancelled, expired),
    started_at TIMESTAMP,
    expires_at TIMESTAMP,
    stripe_subscription_id VARCHAR
);

CREATE TABLE usage (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    tracks_processed INT,
    month_year VARCHAR,
    tier VARCHAR
);

Backend (billing.py):
```python
from datetime import datetime

TIER_LIMITS = {
    'free': {'tracks_per_month': 3, 'formats': ['mp3']},
    'pro': {'tracks_per_month': 999, 'formats': ['wav', 'mp3', 'flac']},
    'studio': {'tracks_per_month': 999, 'formats': ['wav', 'mp3', 'flac', 'stems']},
}

def get_user_tier(user_id):
    subscription = db.query(Subscription).filter_by(user_id=user_id).first()
    if not subscription or subscription.status != 'active':
        return 'free'
    return subscription.tier

def check_usage_limit(user_id):
    tier = get_user_tier(user_id)
    
    # Count tracks this month
    this_month = datetime.now().strftime('%Y-%m')
    usage = db.query(Usage).filter_by(
        user_id=user_id,
        month_year=this_month,
        tier=tier
    ).first()
    
    tracks_used = usage.tracks_processed if usage else 0
    limit = TIER_LIMITS[tier]['tracks_per_month']
    
    if tracks_used >= limit:
        raise HTTPException(status_code=429, detail="Usage limit reached")
    
    return True

@app.post("/api/master")
async def master_audio(file: UploadFile, token: str = Depends(security)):
    user_id = verify_token(token)
    check_usage_limit(user_id)  # Check quota
    
    # ... process file ...
    
    # Increment usage
    increment_usage(user_id)
```

**Frontend - Tier Selector:**
```html
<div class="pricing">
    <div class="tier-card" onclick="selectTier('free')">
        <h3>Free</h3>
        <p>$0/month</p>
        <ul>
            <li>✓ 3 tracks/month</li>
            <li>✓ MP3 only</li>
            <li>✗ Custom genres</li>
        </ul>
    </div>
    <div class="tier-card" onclick="selectTier('pro')">
        <h3>Pro</h3>
        <p>$4.99/month</p>
        <ul>
            <li>✓ Unlimited tracks</li>
            <li>✓ WAV 24-bit</li>
            <li>✓ Custom genres</li>
        </ul>
    </div>
    <div class="tier-card" onclick="selectTier('studio')">
        <h3>Studio</h3>
        <p>$24.99/month</p>
        <ul>
            <li>✓ Everything</li>
            <li>✓ Stem export</li>
            <li>✓ API access</li>
        </ul>
    </div>
</div>
```

**Estimated Lines of Code:**
- Backend: ~150 lines
- Frontend: ~200 lines
- Total: ~350 lines

---

### 4.3 💰 Stripe Payment Integration
**Status:** 🟡 Credential-gated (2026-08-15; configure Stripe before live checkout)  
**Priority:** ⭐⭐⭐⭐⭐ (Revenue Stream)  
**Effort:** 1-2 days

**Description:**
Integrate Stripe for credit card processing, subscriptions.

**Implementation Details:**
```python
# In requirements.txt
stripe==5.4.0

# backend/payment.py
import stripe
from fastapi import Depends

stripe.api_key = "sk_live_xxxxx"

@app.post("/api/create-checkout")
async def create_checkout(tier: str, user_id: int = Depends(get_user_id)):
    prices = {
        'pro': 'price_xxxxx',      # From Stripe dashboard
        'studio': 'price_yyyyy'
    }
    
    session = stripe.checkout.Session.create(
        payment_method_types=['card'],
        line_items=[{
            'price': prices[tier],
            'quantity': 1,
        }],
        mode='subscription',
        customer_email=get_user_email(user_id),
        metadata={'user_id': user_id},
        success_url='http://yoursite.com/success?session_id={CHECKOUT_SESSION_ID}',
        cancel_url='http://yoursite.com/cancel'
    )
    
    return {'checkout_url': session.url}

@app.post("/api/webhook")
async def webhook(request):
    event = stripe.Event.construct_from(
        json.loads(await request.body()), stripe.api_key
    )
    
    if event['type'] == 'checkout.session.completed':
        session = event['data']['object']
        user_id = session['metadata']['user_id']
        
        # Update subscription in database
        create_subscription(
            user_id=user_id,
            stripe_subscription_id=session['subscription'],
            tier='pro' if 'pro' in session else 'studio'
        )
    
    return {'status': 'ok'}
```

**Frontend:**
```html
<button onclick="checkout('pro')">Subscribe to Pro</button>

<script>
async function checkout(tier) {
    const res = await fetch('/api/create-checkout', {
        method: 'POST',
        body: JSON.stringify({tier}),
        headers: {'Authorization': `Bearer ${localStorage.getItem('token')}`}
    });
    
    const data = await res.json();
    window.location.href = data.checkout_url;
}
</script>
```

**Estimated Lines of Code:**
- Backend: ~120 lines
- Frontend: ~60 lines
- Total: ~180 lines

---

### 4.4 🔌 DAW Plugin API
**Status:** ✅ Implemented (2026-08-15; authenticated remote REST mastering)  
**Priority:** ⭐⭐⭐⭐ (High Impact)  
**Effort:** 2-3 days

**Description:**
Ableton/Logic/ProTools integration - right-click to master without exporting.

**Implementation Details:**
```
Advanced feature - requires:
1. REST API endpoint for processing
2. VST/AU plugin wrapper (complex)
3. Documentation for DAW integration

Simplified Version (First Pass):
- Just create REST API endpoint
- Users manually call it from terminal/script
- Full VST plugin development is later phase

@app.post("/api/master-remote")
async def master_remote(
    file_path: str,
    output_path: str,
    genre: str = "auto",
    token: str = Depends(security)
):
    """
    Remote mastering - called from DAW or command line
    Usage: curl -X POST http://api.stubborn-master.com/api/master-remote \
        -H "Authorization: Bearer TOKEN" \
        -d "file_path=/Users/me/unmastered.wav"
    """
    user_id = verify_token(token)
    check_usage_limit(user_id)
    
    # Read file from local path
    audio, sr = sf.read(file_path)
    
    # Master it
    mastered = run_production_master_with_params(audio, sr, genre)
    
    # Save to output path
    sf.write(output_path, mastered, sr)
    
    increment_usage(user_id)
    
    return {'status': 'success', 'output': output_path}
```

**This can be phased:**
- Phase 1: REST API (done above) - allow calling from anywhere
- Phase 2: Command-line wrapper script
- Phase 3: Full VST/AU plugin (requires specialized knowledge)

**Estimated Lines of Code:**
- Backend: ~80 lines
- Plugin wrapper: ~500 lines (Phase 2)
- Total Phase 1: ~80 lines

---

### 4.5 📊 Admin Dashboard & Analytics
**Status:** ✅ Implemented (2026-08-15)  
**Priority:** ⭐⭐⭐ (For Operations)  
**Effort:** 2-3 days

**Description:**
Dashboard to track users, usage, revenue, model performance.

**Implementation Details:**
```
Admin Dashboard Features:
- Total Users: 1,234
- Active Subscriptions: 342 (27.7%)
- This Month Revenue: $2,840
- Average Track Process Time: 8.3s
- Model Accuracy: 94.2% (user satisfaction)
- Top Genres: HipHop (35%), EDM (28%), Acoustic (22%)

New Backend Endpoints:
GET /api/admin/stats (requires admin token)
GET /api/admin/users
GET /api/admin/revenue
POST /api/admin/model-performance

Frontend: Simple HTML dashboard with Charts.js
```

**Estimated Lines of Code:**
- Backend: ~150 lines
- Frontend: ~200 lines
- Total: ~350 lines

---

## Summary: Tier 4
- **Total Implementation Time:** 3-5 days
- **Total New Lines of Code:** ~1,450 lines
- **Skill Level Required:** Advanced (Auth + payments)
- **Result:** Fully monetizable SaaS platform

---

---

# 📈 IMPLEMENTATION ROADMAP (RECOMMENDED ORDER)

## Phase 1: Polish & Engagement (2-3 weeks)
**Goal:** Make system feel professional; increase user engagement

1. **Week 1:**
   - [ ] Tier 1.1 - Metrics Dashboard
   - [ ] Tier 1.2 - A/B Comparison
   - [ ] Tier 1.3 - Genre Override

2. **Week 2:**
   - [ ] Tier 1.4 - Batch Processing
   - [ ] Tier 1.5 - Presets & History
   - [ ] Tier 2.1 - Reference Track Matching (HIGHEST PRIORITY)

3. **Week 3:**
   - [ ] Testing, bug fixes
   - [ ] Get beta user feedback
   - [ ] Iterate based on feedback

**Outcome:** Professional tool; ready for beta users

---

## Phase 2: Differentiation (2-3 weeks)
**Goal:** Build features competitors don't have; justify paid tier

1. **Week 4:**
   - [ ] Tier 2.2 - Multiband Compression Visualization
   - [ ] Tier 3.2 - Mastering Style Transfer (VIRAL POTENTIAL)
   - [ ] Tier 2.3 - User Feedback System

2. **Week 5:**
   - [ ] Tier 2.4 - Export Options (MP3, FLAC, etc)
   - [ ] Tier 3.1 - Vocal Enhancement Expert (START TRAINING)
   - [ ] Tier 3.3 - Loudness Wars Detector

3. **Week 6:**
   - [ ] Testing, optimization
   - [ ] Marketing materials
   - [ ] Beta launch announcement

**Outcome:** Unique features; media-worthy differentiation

---

## Phase 3: Monetization (2 weeks)
**Goal:** Enable revenue generation

1. **Week 7:**
   - [ ] Tier 4.1 - Authentication System
   - [ ] Tier 4.2 - Freemium Model & Credits
   - [ ] Tier 4.3 - Stripe Payment Integration

2. **Week 8:**
   - [ ] Tier 4.4 - DAW Plugin API (Phase 1)
   - [ ] Tier 4.5 - Admin Dashboard
   - [ ] Testing, security audit
   - [ ] Launch with paid tiers

**Outcome:** Live SaaS business; revenue streaming in

---

## Phase 4: Growth & Optimization (Ongoing)
**Goal:** Improve based on real user data

- Monthly model retraining (Tier 2.5)
- Add more artist signatures (Tier 3.2 expansion)
- Improve vocal enhancement based on feedback
- Add advanced DAW plugins (Tier 4.4 Phase 2-3)
- Expand to 10+ genres

---

---

# 📚 TECHNICAL NOTES FOR FUTURE IMPLEMENTATION

## Current System Files
```
/
├── master_app.py           (Main inference engine)
├── model.py                (PyTorch model architecture)
├── train_multi_target.py   (Training script)
├── server.py               (FastAPI backend)
├── index.html              (Frontend UI)
├── hardware.py             (Reference: older DSP examples)
├── analyzer.py             (Reference: loudness analysis)
│
├── dataset/
│   ├── hiphop/
│   ├── edm/
│   ├── acoustic/
│   └── metal/
│
├── web_storage/            (Processed files live here)
│   ├── raw_*.wav
│   └── mastered_*.wav
│
├── mastering_brain.pth     (Trained model weights)
├── cluster_centers.npy     (Genre clustering centers)
├── X_dataset.npy           (Training features - 25D)
├── Y_dataset.npy           (Training targets - 20D)
└── feature_scaler.pkl      (MinMaxScaler for normalization)
```

## Dependencies Summary
```
Core Audio: librosa, soundfile, scipy
ML: torch, scikit-learn, numpy
DSP: pedalboard
Loudness: pyloudnorm
Web: fastapi, uvicorn
Job: joblib
Database: sqlite3 (built-in)
Auth: python-jose, pyjwt, bcrypt
Payments: stripe
Scheduling: apscheduler
Visualization: matplotlib (optional, for charts)
```

## Database Schema (When Adding Tier 4)
```sql
-- Users & Auth
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email VARCHAR UNIQUE,
    password_hash VARCHAR,
    tier VARCHAR DEFAULT 'free',
    created_at TIMESTAMP
);

-- Subscriptions
CREATE TABLE subscriptions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    tier VARCHAR,
    stripe_subscription_id VARCHAR,
    expires_at TIMESTAMP
);

-- Usage Tracking
CREATE TABLE usage (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    tracks_processed INT,
    month_year VARCHAR,
    tier VARCHAR
);

-- History
CREATE TABLE processing_history (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    filename VARCHAR,
    genre_routing VARCHAR,
    processing_time FLOAT,
    created_at TIMESTAMP
);

-- Presets
CREATE TABLE presets (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    name VARCHAR,
    eq_low FLOAT,
    eq_mid FLOAT,
    eq_high FLOAT,
    created_at TIMESTAMP
);

-- Feedback
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY,
    user_id INTEGER,
    track_id VARCHAR,
    rating INT,
    comment TEXT,
    created_at TIMESTAMP
);
```

---

# 🎯 ESTIMATED COSTS & TIMELINE

## Development Time (If Implementing All 19 Features)
- Tier 1: 3-4 days (5 features)
- Tier 2: 4-6 days (5 features)
- Tier 3: 5-7 days (4 features)
- Tier 4: 3-5 days (5 features)
- **Total: 15-22 days of development**

## Token/Credit Estimate
- Each day ≈ 10,000-12,000 tokens
- Total ≈ 150,000-250,000 tokens
- Cost at 1-2 cents per 1K tokens: **$1.50 - $5.00**

## Revenue Projection (At Scale)
Assuming:
- 50,000 users
- 10% conversion to Pro ($4.99/month)
- 2% conversion to Studio ($24.99/month)

Monthly Revenue:
- Pro: 50,000 × 0.10 × $4.99 = $24,950
- Studio: 50,000 × 0.02 × $24.99 = $24,990
- **Total: ~$50,000/month**

At typical SaaS churn (5%/month) and retention strategies, this scales to $500K-$1M annual revenue.

---

# 🚀 QUICK START GUIDE FOR FUTURE IMPLEMENTATION

When you're ready to build a feature:

1. **Pick a feature** from roadmap (reference the Phase)
2. **Find its section** in this document
3. **Copy the "Implementation Details"** code snippets
4. **Ask me:** "Build feature X (see line Y in ROADMAP.md)"
5. **I'll integrate it** with current codebase

Example: "Build Tier 1.1 Audio Quality Metrics Dashboard"

This document is your source of truth for what gets built, when, and how.

---

## 📝 Version History
- v1.0 (2026-07-12): Initial complete roadmap created after successful MVP testing

---

**Last Updated:** 2026-07-12  
**Project Status:** Production Ready (v1.0) - Ready for expansion  
**Next Steps:** Push to GitHub + backup this roadmap
