# Stubborn Master

Suggests which of 20 genres a song belongs to, then masters it to the measured standard of the genre you choose.

- **Genre suggestions:** small classifiers trained here on features from [MAEST](https://github.com/palonso/MAEST), a pretrained music model. They suggest three genres; you always choose.
- **Genre standards:** loudness, dynamics, tonal balance and stereo width measured from reference songs.
- **Mastering:** equalisation, width, compression and true-peak limiting that move a song towards the standard within fixed limits.

For non-commercial use: the training data, [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset), is licensed for non-commercial research only, and MAEST (Music Technology Group, Universitat Pompeu Fabra) is CC BY-NC-SA 4.0.

## Run it

Needs Python 3.13.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m engine.maest            # downloads MAEST once, 350 MB
.venv\Scripts\python -m backend.server
```

Open http://127.0.0.1:8001 (change it with `STUBBORN_MASTER_HOST` and `STUBBORN_MASTER_PORT`). API documentation is at `/docs`. With Docker: `docker compose up --build`.

There are no user accounts, so anyone who can reach the server can use it and see its history. Keep it on your own machine or behind a login. Uploads and masters stay in `web_storage/` until you delete them.

## Train it

A GPU is strongly recommended. Install PyTorch for your CUDA version first, for example:

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m training.fetch_corpus     # 45-second excerpts, a few GB, resumable
.venv\Scripts\python -m training.fetch_corpus --extra --per-genre 1800   # more training songs
.venv\Scripts\python -m training.embed            # MAEST features, about 90 minutes
.venv\Scripts\python -m training.build_profiles   # models/genre_profiles.json
.venv\Scripts\python -m training.train            # trains, evaluates, releases if it passes
```

A model is released only if, on artists it never heard, macro-F1 is at least 0.45, top-3 accuracy is at least 0.75, and it beats a simple baseline. Otherwise the previous release stays. Results are in `models/release.json`.

## Use your own standard

Put at least 50 finished songs you own in `references/<genre>/` (for example `references/metal/`) and run `training.build_profiles` again. They replace the open-catalogue standard for that genre. Genre names are listed in `engine/genres.py`. The folder is ignored by git.

## Test it

```powershell
.venv\Scripts\python -m pytest -q -n auto
```

## Layout

| Folder | Contents |
|---|---|
| `engine/` | Audio loading, measurement, genre model, profiles, mastering |
| `training/` | Corpus, training, evaluation and release |
| `backend/` | HTTP API, history, exports |
| `frontend/` | Website, with local copies of GSAP and the Archivo font |
| `models/` | Released model, genre standards and evaluation report |
| `docs/` | Requirements, architecture and implementation log |
