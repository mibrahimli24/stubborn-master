# Implementation Log

Append one entry per implementation pass (one story per pass), **most recent first**. Never edit or delete a previous pass's entry — this file is a traceable history, not a living document.

All passes below: branch `feature/genre-mastering-engine` (pushed 2026-12-22 at the operator's request). Approval basis: Requirement Analysis approved 2026-12-22; Solution Architecture approved in advance by the operator 2026-12-22 (see `docs/APPROVAL_LOG.md`).

---

## Pass: 2026-12-22 — US-9 Existing product features

| Scenario | Status | Test(s) |
|---|---|---|
| Kept features work on the new engine | ✅ Pass | `test_api.py`: batch, reference matching, exports, history |
| Removed features are gone | ✅ Pass | `test_api.py::test_removed_features_are_gone` |

**Deviations:** `.m4a` uploads are no longer accepted. The old server listed them but its audio reader could not open them.

## Pass: 2026-12-22 — US-8 Use it through the web app and API

| Scenario | Status | Test(s) |
|---|---|---|
| Upload to download | ✅ Pass | `test_api.py::test_upload_to_download`; browser run in Edge |
| Unsupported file type | ✅ Pass | `test_unsupported_extension_stores_nothing` |
| File over 250 MB | ✅ Pass | `test_upload_limit_boundary` (limit, limit ± 1 byte) |

**Invariants matched:** uploads never collide (`test_same_filename_does_not_collide`); only `frontend/` is served (`test_project_files_are_not_served`).

**Found and fixed:** the previous server exposed the whole project folder, including `.env` and `web_storage/app.db`, to anyone who could reach it.

## Pass: 2026-12-22 — US-7 Master to the genre standard

| Scenario | Status | Test(s) |
|---|---|---|
| Unmastered song reaches the standard | ✅ Pass | `test_mastering.py::test_master_reaches_genre_standard` (mono, stereo) |
| Streaming loudness | ✅ Pass | `test_streaming_target` |
| Target would need excessive limiting | ✅ Pass | `test_excessive_limiting_stops_and_is_reported` |
| Song already appears mastered | ✅ Pass | `test_already_mastered_needs_confirmation`, `test_api.py::test_already_mastered_needs_confirmation` |

**Deviations:** "tonal balance is no further from the profile" is checked with a 0.05 dB measurement tolerance, because limiting alone shifts a perfectly matched song by a trace. If no EQ strength keeps within it, the result is the one with no EQ.

## Pass: 2026-12-22 — US-6 Build genre standards from measurements

| Scenario | Status | Test(s) |
|---|---|---|
| Profile is built | ✅ Pass | `test_profile_statistics_and_origin`, `test_supplied_releases_replace_the_open_corpus_at_fifty` |
| Too few reference tracks | ✅ Pass | `test_profile_needs_fifty_tracks` (0, 49, 50, 51) |

**Deviations:** at most 200 training tracks per genre are measured, to keep the build short.

## Pass: 2026-12-22 — US-5 Control training data

| Scenario | Status | Test(s) |
|---|---|---|
| Track with a permitted licence | ✅ Pass | `test_corpus.py::test_accepted_track_is_stored_with_all_fields` |
| Track without a permitted licence | ✅ Pass | `test_rejected_track_is_excluded_with_reason`, `test_licence_allow_list` |

**Result:** 15,110 tracks accepted, 23 excluded over licences.

## Pass: 2026-12-22 — US-4 Train and evaluate reproducibly

**Status: in progress.** The code is finished and tested, but the real model has not been trained, so there is no released model and no genre standards yet.

| Scenario | Status | Test(s) |
|---|---|---|
| Model meets the release bar | ⏳ Waiting for training | Arithmetic: `test_training.py`; bar: `test_model.py::test_release_bar` |
| Model misses the release bar | ✅ Pass | `test_refused_release_keeps_the_previous_one` |
| Artist appears in more than one split | ✅ Pass | `test_shared_artist_refuses_training` |

## Pass: 2026-12-22 — US-2 and US-3 Identify and correct the genre

| Scenario | Status | Test(s) |
|---|---|---|
| Supported song | ✅ Pass | `test_model.py::test_prediction_contract` |
| Unusable audio | ✅ Pass | `test_ten_seconds_of_audible_audio_is_the_minimum`, `test_silence_and_non_audio_are_rejected` |
| User overrides the genre | ✅ Pass | `test_api.py::test_override_is_used_and_recorded` |
| Low confidence stops automatic mastering | ✅ Pass | `test_low_confidence_asks_instead_of_mastering`, `test_confidence_threshold_is_inclusive` |
| Unsupported genre is chosen | ✅ Pass | `test_unsupported_genre_lists_the_supported_ones` |

## Pass: 2026-12-22 — US-1 Retire the current model

| Scenario | Status | Test(s) |
|---|---|---|
| Old model is gone | ✅ Pass | `test_retirement.py` |
| Mastering is requested before a new model exists | ✅ Pass | `test_api.py::test_no_model_means_unavailable_and_no_files` |

---

## Process notes

- The operator asked not to be consulted, so branch and commits were made without a separate approval for each. The push was requested explicitly; no pull request was opened.
- Stories share one branch instead of one each, because each depends on the one before.
