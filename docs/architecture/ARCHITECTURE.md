# Architecture Atlas

Central index of solution-architect output for this repository. Only requirements `Approved` (Stage: Requirement Analysis) in [docs/APPROVAL_LOG.md](../APPROVAL_LOG.md) may be modeled here.

## Linked Architecture Documents

| File | Scope / Topic | Started (commit) | Status |
|---|---|---|---|
| (this file) | Genre identification and genre-standard mastering | `ad6dc34` | Active |

## System Shape

```
training (offline)                          serving
fetch -> manifest -> split -> train -> evaluate -> release -> models/
                         \-> profiles ----------------^          |
upload -> validate -> classify -> user confirms genre -> master -> compare/download
```

| Module | Responsibility |
|---|---|
| `engine/` | Genres, audio loading, measurement, model, inference, profiles, mastering. No web code. |
| `training/` | Corpus fetch, splits, training, evaluation, profile building, release gate. |
| `backend/` | HTTP API, storage, history. |
| `frontend/` | Static site. The only directory served as files. |
| `models/` | Released model, profiles and evaluation report. |

## Data Models

### Entity: Genre
Traces to: US-2, US-3

| Field | Type | Unit | Constraints |
|---|---|---|---|
| id | string | — | Required, unique, one of 20 fixed slugs |
| name | string | — | Required |
| tags | set of string | — | Source tags mapped to this genre; no tag maps to two genres |
| tier | integer | — | 0 scarce, 1 specific, 2 broad; decides labels for multi-tag tracks |

**Invariants:** exactly 20 genres; order is fixed and matches model output order.

**Boundary Behavior:** a track is labelled only if its lowest-numbered tier contains exactly one genre; none or several means the track is excluded. An unknown id is rejected with the list of valid ids.

**Concurrency:** immutable constant, no race.

### Entity: CorpusTrack
Traces to: US-5

| Field | Type | Unit | Constraints |
|---|---|---|---|
| track_id, artist_id | string | — | Required |
| title, artist | string | — | Required |
| source, source_url, license | string | — | Required; licence must be on the approved list |
| genre | Genre.id | — | Required |
| path | string | — | Relative to repository root |

**Invariants:** every accepted track has all fields; every manifest entry has an approved licence.

**Boundary Behavior:** a missing or non-Creative-Commons licence excludes the track and logs the reason. At most 12 tracks per artist per genre and 900 per genre. Empty manifest: training refuses to start.

**Concurrency:** parallel downloads write to a temporary name and rename; one process writes the manifest after all downloads, so an interrupted run leaves the old manifest intact and can resume.

### Entity: Split
Traces to: US-4

| Field | Type | Unit | Constraints |
|---|---|---|---|
| train, validation, test | list of track_id | — | About 70 / 15 / 15 percent of artists per genre |
| seed | integer | — | Required |

**Invariants:** no artist appears in two parts, across all genres; every genre appears in every part.

**Boundary Behavior:** one shared artist is enough to refuse training, naming the artist.

**Concurrency:** computed from manifest and seed; the same inputs give the same split.

### Entity: GenrePrediction
Traces to: US-2, US-3

| Field | Type | Unit | Constraints |
|---|---|---|---|
| suggestions | list of (Genre.id, float) | probability 0–1 | Exactly 3 shown, descending |

**Invariants:** probabilities over 20 genres sum to 1; no suggestion is ever applied without a person choosing a genre.

**Boundary Behavior:** a missing genre is refused however confident the first suggestion is. Input needs at least 10.0 s of audible audio (400 ms blocks above -60 dBFS RMS) and at most 20 min; outside that it is rejected.

**Concurrency:** the model is read-only after load; loading is cached.

### Entity: GenreProfile
Traces to: US-6

| Field | Type | Unit | Constraints |
|---|---|---|---|
| loudness | median, p25, p75 | LUFS | Integrated, ITU-R BS.1770 |
| peak_to_loudness | median, p25, p75 | LU | True peak minus loudness |
| tonal | 10 x (median, p25, p75) | dB | Octave bands 31.5 Hz–16 kHz, relative to the mean of the bands |
| width | median, p25, p75 | dB | Side-to-mid energy |
| tracks, source | integer, string | — | tracks >= 50 |

**Invariants:** p25 <= median <= p75 for every measurement; only training-split or operator-supplied tracks are used.

**Boundary Behavior:** 49 tracks gives no profile and a reported shortfall; 50 gives a profile. Mono tracks are left out of the width statistic only.

**Concurrency:** written to a temporary file, then renamed.

### Entity: Master
Traces to: US-7, US-8

| Field | Type | Unit | Constraints |
|---|---|---|---|
| track_id | UUID | — | One directory per upload |
| detected_genre, selected_genre | Genre.id | — | Both recorded |
| target_loudness | float | LUFS | Profile median, or -14 for streaming |
| ceiling | float | dBTP | -2 if target > -14, otherwise -1 |
| eq_gains | 10 floats | dB | Each within ±6 |
| loudness_reached | float | LUFS | — |
| target_met | boolean | — | Within 0.5 LU |

**Invariants:** true peak <= ceiling (4x oversampled); tonal distance to profile does not increase; sample rate, channels and frame count are unchanged.

**Boundary Behavior:** peak reduction is limited to 8 dB; if the target needs more, stop there with `target_met = false`. Source loudness >= target needs confirmation. A target of exactly -14 uses -1 dBTP. Silence never reaches mastering.

**Concurrency:** uploads get unique directories, so equal filenames never collide (they do today). A process-wide lock runs one mastering job at a time because each holds a whole song in memory. Output is written to a temporary name then renamed; repeating a request is last-write-wins.

### Entity: Release
Traces to: US-1, US-4

| Field | Type | Unit | Constraints |
|---|---|---|---|
| model file, sha256 | file, string | — | Hash checked at load |
| temperature | float | — | Set on validation only |
| report | JSON | — | Metrics, data version, split seed, confusion matrix |

**Invariants:** a release exists only if macro-F1 >= 0.45, top-3 >= 0.75, and macro-F1 > baseline.

**Boundary Behavior:** 0.45 and 0.75 pass; macro-F1 equal to the baseline fails. No release: mastering and analysis return HTTP 503.

**Concurrency:** the release description is renamed into place last, so a reader never sees half a release.

## Technology / Design Decisions

### Decision: Training data source

| Option | Benefits | Drawbacks | Chosen |
|---|---|---|---|
| Jamendo excerpts (Hugging Face mirror) | All 20 genres, artist ids, per-track licences, one encoding | Low-bitrate Opus; uploader tags are noisy; third-party mirror | ✅ |
| FMA | Fast official host | No Trance | ❌ |
| FMA plus Jamendo for Trance | More data | Different encoding for one genre | ❌ |

**Why Jamendo excerpts:** one source for every genre. The official host returned HTTP 503 on 2026-12-22, hence the mirror. A 45-second middle excerpt per track keeps the download to a few gigabytes.
**Why not FMA:** cannot cover the approved genre list.
**Why not both:** the model could recognise the encoding instead of Trance.

### Decision: Classifier

Revised 2026-12-22 after two from-scratch models missed the release bar.

| Option | Benefits | Drawbacks | Chosen |
|---|---|---|---|
| Small classifiers on MAEST features | Best validation score (macro-F1 0.468, top-3 0.776); trains in under a minute | 350 MB download; CC BY-NC-SA 4.0; not from scratch | ✅ |
| Residual CNN from random weights | Self-contained | Validation macro-F1 0.386, top-3 0.707, even with twice the songs | ❌ (removed; in git history) |
| About 12 merged genres | Would probably score higher | Loses separate standards, such as house and techno | ❌ |

**Why MAEST:** it was trained on 3.3 million tracks to recognise 400 Discogs styles, and its licence fits a non-commercial project. Its own code is not run: `engine/maest.py` computes the input and the standard Transformers library loads the weights, which are checked against a fixed checksum.
**Why seven classifiers:** they see different layers of MAEST, and their average beat each one alone.
**Input level:** songs are brought to a typical level first. On 420 validation songs, a 12 dB cut changed the first suggestion for 17% of them without this step and 6% with it.
**Known limit:** labels are uploader tags. Pop, rock, indie and R&B overlap most and score lowest.

### Decision: Mastering

| Option | Benefits | Drawbacks | Chosen |
|---|---|---|---|
| Measured profile plus EQ, width, compression and true-peak limiting | Explainable, testable limits | No creative judgement | ✅ |
| Neural audio-to-audio | Could learn subtleties | Needs paired data that does not exist | ❌ |
| Existing 3-band chain | Already written | Too coarse; its limiter does not control true peak | ❌ |

**Why the profile chain:** every acceptance criterion can be checked by measurement.
**Why not neural:** no training pairs.
**Why not the existing chain:** cannot meet the true-peak criterion.

### Decision: Frontend

| Option | Benefits | Drawbacks | Chosen |
|---|---|---|---|
| Static HTML, CSS and JS with a local copy of GSAP | No build step (Node is not installed); works offline | Manual DOM updates | ✅ |
| React and a bundler | Component model | Needs Node and a build | ❌ |
| Existing page and CDN Tailwind | No work | Built around removed features; needs a CDN | ❌ |

**Why static:** one page with one flow.
**Why not React:** cost without a matching need.
**Why not the existing page:** most of it controls features being removed.

## Known Limits

- Excerpts come from the middle of songs, so profile loudness is probably slightly higher than whole-song loudness.
- Profiles describe independent releases until the operator supplies commercial ones (OQ-2).
- The 16 kHz band is the least reliable because of the source encoding.

## Open Questions

| ID | Question | Raised By | Status | Resolution |
|---|---|---|---|---|
| AQ-1 | Should existing files in `web_storage/` and the account tables be deleted with the features that used them? | solution-architect | Open | Left untouched meanwhile; nothing depends on the answer |
