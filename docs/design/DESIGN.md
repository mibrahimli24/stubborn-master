# Design & Requirements Atlas

Central index of requirement analysis output for this repository. Individual sessions may split their work into `DESIGN_<commit-id>.md` files (see [requirement-analysis SKILL.md](../../.claude/skills/requirement-analysis/SKILL.md)) when this file grows too large; every such file must be listed below.

## Linked Design Documents

| File | Scope / Topic | Started (commit) | Status |
|---|---|---|---|
| (this file) | Genre identification and genre-standard mastering | `ad6dc34` | Active |

## Request

Remove the current model. Build a new one from scratch that identifies the top 20 music-industry genres from a song, then fits an unmastered song to the industry standard of that genre. Library and surrounding design choices are delegated.

## Decisions Made Under Delegated Authority

The operator delegated design choices ("i give all the authority to you"). These are choices, not facts about what the operator wants; any of them can be changed at approval.

| ID | Decision | Why |
|---|---|---|
| D-1 | **Changed 2026-12-22 by the operator.** Genre classifiers are trained in this project on features from MAEST, a pretrained music model. Originally: random weights only. | Two models trained from scratch missed the release bar (validation macro-F1 0.384 and 0.386). |
| D-2 | The system has two parts: a trained genre classifier, and a mastering stage that fits audio to a measured profile of that genre with signal processing. | No paired unmastered/mastered songs exist in the repo, so a network that learns mastering directly has nothing to learn from. The old model trained against hand-written curves for this reason. |
| D-3 | The 20 genres are those in the table below. | No authoritative "top 20" list was found. This list combines widely consumed genres with those that have enough open training data. |
| D-4 | One primary genre per song, plus the top three with confidences. | Mastering needs one target; real songs often straddle genres. |
| D-5 | Evaluation keeps every artist in only one of train, validation or test. | Otherwise the score partly measures artist recognition. |
| D-6 | **Changed 2026-12-22 by the operator.** Release bar on the held-out test set: macro-F1 at least 0.45, top-3 accuracy at least 0.75, and macro-F1 above a simple baseline on the same split. Originally 0.50 and 0.80. | MAEST reached 0.468 and 0.776 on validation. The operator accepted a score just below the original bar on condition that the model only suggests (D-7). The exact lower numbers were chosen by the implementer before the test set was used. |
| D-7 | **Changed 2026-12-22 by the operator.** The model never chooses the genre. It suggests three, and a person always chooses before mastering. A batch is mastered to one chosen genre. | A wrong suggestion cannot produce the wrong master. Replaces the confidence threshold. |
| D-8 | Default loudness is the genre profile's. A "streaming" option targets -14 LUFS. | Genre norms and platform playback levels are different goals. |
| D-9 | True-peak ceiling is -1 dBTP, or -2 dBTP when the master is louder than -14 LUFS. | [Spotify's published guidance](https://support.spotify.com/us/artists/article/loudness-normalization/). |
| D-10 | Tolerances: loudness within 0.5 LU of target; no EQ band moves more than 6 dB. | Keeps mastering corrective; the 6 dB limit matches the existing reference matcher. |
| D-11 | The old model is removed first, as requested. Mastering is unavailable until the new model ships. | The operator set this order. |

### Proposed genres (D-3)

Counts are tracks / artists. MTG-Jamendo combined rows sum several tags, so a track can be counted twice; `≥` gives the largest single tag's artist count. FMA "commercial" counts only tracks whose licence allows commercial use and derivatives.

| Genre | MTG-Jamendo (non-commercial use only) | FMA, commercial-compatible |
|---|---|---|
| Pop | 7,805 / 993 | 1,733 / 234 |
| Rock | 6,865 / 1,019 | 2,521 / 298 |
| Hip-Hop | 2,657 / 335 | 1,203 / 137 |
| R&B / Soul | 1,072 / ≥163 | 186 / 22 |
| House | 2,169 / 327 | 202 / 23 |
| Techno | 2,179 / 346 | 257 / 27 |
| Trance | 1,528 / 267 | no such genre label |
| Drum & Bass | 501 / 140 | 34 / 6 |
| Ambient | 7,570 / 884 | 1,360 / 92 |
| Metal | 1,435 / 232 | 113 / 24 |
| Punk | 729 / 161 | 341 / 54 |
| Indie / Alternative | 6,393 / ≥634 | 527 / 50 (Indie-Rock) |
| Folk / Acoustic | 2,498 / 347 | 1,573 / 95 |
| Country | 584 / 126 | 226 / 36 |
| Jazz | 2,371 / 402 | 256 / 34 |
| Blues | 1,082 / 253 | 100 / 23 |
| Classical | 5,602 / 567 | 889 / 93 |
| Reggae / Dub | 1,690 / ≥206 | 25 / 6 |
| Latin | 704 / 140 | 53 / 17 |
| Funk / Disco | 1,730 / ≥319 | 139 / ≥14 |

Not included: K-Pop and Afrobeats. Both matter commercially, but neither has a tag in MTG-Jamendo (its nearest is `african`, 121 tracks). Adding either requires labelled audio from the operator and replacing a genre above.

## Constraints Found

- The current model was trained on 45 tracks against hand-designed targets; none of its data is enough for 20 genres.
- [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) is "solely for non-commercial research and academic use" without written authorisation from Jamendo.
- [FMA](https://github.com/mdeff/fma) audio is licensed per track: 11,582 of 106,574 tracks passed a commercial-use licence filter based on licence names. This is a screen, not legal advice.
- Both sources are Creative Commons catalogues, not major-label releases, so averages from them do not automatically represent commercial masters.
- This machine has an RTX 3050 with 4 GB of memory and 108 GB of free disk. The installed PyTorch is CPU-only, so GPU training needs a different build.
- The 29 local WAVs labelled "Unmastered" have no mastered counterparts. They suit mastering tests, not training targets.

## User Stories

### US-1: Retire the current model
As the operator
I want the existing model and everything that exists only to train it removed
So that the new system starts clean

### US-2: Identify a song's genre
As a musician
I want my song's genre identified from the 20 supported genres
So that it is mastered against the right standard

### US-3: Correct the genre
As a musician
I want to override the genre, and be asked when the system is unsure
So that a wrong guess does not ruin my master

### US-4: Train and evaluate reproducibly
As the operator
I want repeatable training with an honest held-out evaluation
So that I know how well the model works before releasing it

### US-5: Control training data
As the operator
I want every training track to have a recorded source and permitted licence
So that the model can be used for its intended purpose

### US-6: Build genre standards from measurements
As the operator
I want each genre's standard measured from reference tracks
So that "industry standard" is evidence rather than hand-picked numbers

### US-7: Master to the genre standard
As a musician
I want my unmastered song fitted to its genre's standard
So that it sits alongside releases in that genre

### US-8: Use it through the web app and API
As a musician
I want to upload, see the genre, compare and download
So that I can use the system without code

### US-9: Existing product features
As the operator
I want a clear outcome for each feature not tied to the new model
So that nothing is lost or kept by accident

Outcome (OQ-3): keep batch, reference matching, exports and history; remove the rest.

## Gherkin Acceptance Criteria

```gherkin
Feature: US-1 Retire the current model

  Scenario: Old model is gone
    Given the retirement change is applied
    When the repository is searched
    Then the MasteringBrain code, its weights, its feature scaler and its training scripts are absent
    And no remaining code imports them

  Scenario: Mastering is requested before a new model exists
    Given no released genre model is installed
    When a user submits a valid song for mastering
    Then the request is rejected with a "model unavailable" error
    And no output file is created
```

```gherkin
Feature: US-2 Identify a song's genre

  Scenario: Supported song
    Given a released genre model
    And a valid song containing at least 10 seconds of non-silent audio
    When the song is analysed
    Then one primary genre from the 20 supported genres is returned
    And the top three genres are returned with confidences in descending order

  Scenario Outline: Unusable audio
    Given a released genre model
    When <input> is analysed
    Then it is rejected with a message naming the problem
    And no genre is returned

    Examples:
      | input                                         |
      | a file that is not decodable audio            |
      | a silent file                                 |
      | a file with under 10 seconds of audible audio |
```

```gherkin
Feature: US-3 Correct the genre

  Scenario: User overrides the genre
    Given a song identified as "Rock"
    When the user selects "Metal"
    Then the song is mastered to the "Metal" profile
    And the result records both the detected and the selected genre

  Scenario: Mastering waits for a chosen genre
    Given an analysed song, however confident the suggestion is
    When mastering is requested without a genre
    Then no master is created
    And the user is asked to choose a genre, with the top three listed first

  Scenario: Unsupported genre is chosen
    When a genre outside the 20 supported genres is submitted
    Then the request is rejected and lists the supported genres
```

```gherkin
Feature: US-4 Train and evaluate reproducibly

  Scenario: Model meets the release bar
    Given genre classifiers trained on MAEST features
    When it is evaluated on the held-out test set
    Then macro-F1, top-1 accuracy, top-3 accuracy, per-genre scores and a confusion matrix are reported
    And the report records the data version, split and random seed
    And the model may be released if it meets every condition in D-6

  Scenario: Model misses the release bar
    Given an evaluated model that fails any condition in D-6
    When release is attempted
    Then release is refused and the failed condition is named
    And any previously released model is unchanged

  Scenario: Artist appears in more than one split
    Given a split where one artist appears in both training and test data
    When training is started
    Then training is refused and the artist is named
```

```gherkin
Feature: US-5 Control training data

  Scenario: Track with a permitted licence
    Given a track with source, artist, genre and a licence on the approved list
    When it is added to the training set
    Then it is accepted and those fields are stored in the manifest

  Scenario: Track without a permitted licence
    Given a track whose licence is missing or not on the approved list
    When it is added to the training set
    Then it is excluded and the reason is logged
```

Approved licences (OQ-1): any Creative Commons licence, CC0 and public domain, for non-commercial use only.

```gherkin
Feature: US-6 Build genre standards from measurements

  Scenario: Profile is built
    Given at least 50 accepted reference tracks for a genre
    When its profile is built
    Then it contains the median and spread of loudness, dynamics, tonal balance and stereo width
    And it records the number and source of the tracks measured

  Scenario: Too few reference tracks
    Given fewer than 50 accepted reference tracks for a genre
    When its profile is built
    Then no profile is produced and the shortfall is reported
```

Accepted reference tracks (OQ-2): training-split tracks of the open corpus, or, where the operator supplies them, commercial releases the operator lawfully holds. Operator-supplied tracks replace the open-corpus tracks for that genre.

```gherkin
Feature: US-7 Master to the genre standard

  Scenario: Unmastered song reaches the standard
    Given a valid unmastered song and a genre with a profile
    When the song is mastered with the default loudness option
    Then integrated loudness is within 0.5 LU of the profile's median
    And true peak does not exceed the ceiling in D-9
    And tonal balance is no further from the profile than before
    And no EQ band is changed by more than 6 dB
    And sample rate, channel count and duration are unchanged

  Scenario: Streaming loudness
    Given a valid unmastered song
    When it is mastered with the "streaming" option
    Then integrated loudness is within 0.5 LU of -14 LUFS
    And true peak does not exceed -1 dBTP

  Scenario: Target would need excessive limiting
    Given a song that cannot reach the target within the configured limiting maximum
    When it is mastered
    Then processing stops at that maximum
    And the result states the loudness reached and that the target was missed

  Scenario: Song already appears mastered
    Given a song already at or above the target loudness
    When mastering is requested
    Then no master is created until the user confirms
    And the user is told the song appears to be mastered already
```

```gherkin
Feature: US-8 Use it through the web app and API

  Scenario: Upload to download
    Given a released genre model
    When a user uploads a valid song and accepts the detected genre
    Then they can compare the original and master at matched loudness
    And see before-and-after measurements against the genre profile
    And download the master as WAV

  Scenario: Unsupported file type
    When a user uploads a file with an unsupported extension
    Then the request is rejected with HTTP 415 and nothing is stored

  Scenario: File over 250 MB
    When a user uploads a file larger than 250 MB
    Then the request is rejected with HTTP 413 and no partial file remains
```

```gherkin
Feature: US-9 Existing product features

  Scenario: Kept features work on the new engine
    Given a released genre model
    When a user masters a batch, matches a reference, exports a master or opens history
    Then each works without an account

  Scenario: Removed features are gone
    When a client calls an account, subscription, checkout, admin, remote, style, preset, vocal, loudness-check or mix-assistant endpoint
    Then the response is HTTP 404
```

## Open Questions

| ID | Question | Raised By | Status | Resolution |
|---|---|---|---|---|
| OQ-1 | Will this be sold or used commercially, or is it a non-commercial/learning project? Non-commercial use opens MTG-Jamendo, which covers all 20 genres. Commercial use rules it out without Jamendo's authorisation, and commercially licensed FMA tracks are too few for several genres (Reggae 25, Drum & Bass 34, Latin 53, Trance none). Blocks US-5. | requirement-analysis | Resolved | Operator, 2026-12-22: "non-commercial". MTG-Jamendo and all Creative Commons licences are permitted. |
| OQ-2 | What defines "industry standard"? (a) Measurements of the open Creative Commons catalogue: available now, but reflects independent releases. (b) Measurements of commercial releases the operator lawfully holds: closest to the request, but the operator must supply tracks per genre. (c) Start with (a) and replace each genre with (b) as tracks arrive. Blocks US-6. | requirement-analysis | Resolved | Operator, 2026-12-22: "go with your recommendations". Option (c): start with the open catalogue; an operator-supplied set replaces a genre's profile when present. |
| OQ-3 | Which existing features stay? Candidates: accounts, subscriptions/checkout, admin, remote mastering, batch, reference matching, style presets, vocal enhancement, loudness check, mix assistant, export formats, history/feedback, saved presets. Blocks US-9. | requirement-analysis | Resolved | Operator, 2026-12-22: "go with your recommendations". Keep batch, reference matching, exports, history. Drop subscriptions/checkout, admin, accounts, remote mastering, style presets, saved presets, vocal enhancement, loudness check, mix assistant. |
