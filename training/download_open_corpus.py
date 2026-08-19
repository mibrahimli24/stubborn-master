"""Download a small, attribution-preserving FMA subset.

FMA tracks carry per-track Creative Commons metadata. This script only records
tracks with a commercial-use-compatible license and keeps the source metadata
beside every downloaded file. It intentionally does not scrape commercial music.
"""

import argparse
import ast
import csv
import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

try:
    from training.corpus_config import CORPUS_ROOT, MANIFEST_PATH, normalize_family
except ModuleNotFoundError:
    from corpus_config import CORPUS_ROOT, MANIFEST_PATH, normalize_family


METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
TRACK_ARCHIVE_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
TRACK_BASE_URL = "https://files.freemusicarchive.org/storage-freemusicarchive-org/"
COMMERCIAL_LICENSEES = ("/by/", "/by-sa/")


def download_bytes(url):
    request = Request(url, headers={"User-Agent": "stubborn-master-training/1.0"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def load_candidates(metadata_bytes, limit):
    with zipfile.ZipFile(io.BytesIO(metadata_bytes)) as archive:
        names = [name for name in archive.namelist() if name.endswith("tracks.csv")]
        if not names:
            raise RuntimeError("FMA metadata archive did not contain tracks.csv")
        with archive.open(names[0]) as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"), skipinitialspace=True)
            candidates = []
            for row in rows:
                license_name = row.get("license_url", "")
                try:
                    genres = ast.literal_eval(row.get("track_genres", "[]") or "[]")
                except (SyntaxError, ValueError):
                    genres = []
                genre = genres[0].get("genre_title", "") if genres else ""
                track_id = row.get("track_id", "").strip()
                if not track_id or not any(value in license_name.lower() for value in COMMERCIAL_LICENSEES) or not genre:
                    continue
                candidates.append({"track_id": track_id, "genre": normalize_family(genre), "license": license_name,
                                   "artist": row.get("artist_name", ""), "title": row.get("track_title", ""),
                                   "track_file": row.get("track_file", "")})
                if len(candidates) >= limit:
                    break
            return candidates


def extract_selected_tracks(archive_bytes, candidates):
    wanted = {f"{int(item['track_id']):06d}" for item in candidates}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = {Path(name).stem: name for name in archive.namelist() if name.lower().endswith((".mp3", ".wav"))}
        selected = []
        for item in candidates:
            member = members.get(item["track_id"].zfill(6))
            if not member:
                continue
            target = CORPUS_ROOT / "audio" / item["genre"] / f"fma_{item['track_id']}.mp3"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
            selected.append({**item, "path": str(target.relative_to(CORPUS_ROOT))})
        return selected


def download_selected_tracks(candidates):
    selected = []
    for item in candidates:
        if not item.get("track_file"):
            continue
        target = CORPUS_ROOT / "audio" / item["genre"] / f"fma_{item['track_id']}.mp3"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.write_bytes(download_bytes(TRACK_BASE_URL + item["track_file"]))
        except OSError as exc:
            print(f"Skipping FMA {item['track_id']}: {exc}")
            continue
        selected.append({**item, "path": str(target.relative_to(CORPUS_ROOT))})
        print(f"Downloaded licensed FMA track {item['track_id']} -> {target}")
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--download-audio", action="store_true")
    args = parser.parse_args()
    CORPUS_ROOT.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates(download_bytes(METADATA_URL), args.limit)
    if args.metadata_only:
        selected = [{**item, "path": None} for item in candidates]
    elif args.download_audio:
        selected = download_selected_tracks(candidates)
    else:
        selected = extract_selected_tracks(download_bytes(TRACK_ARCHIVE_URL), candidates)
    with MANIFEST_PATH.open("w", encoding="utf-8") as manifest:
        for item in selected:
            manifest.write(json.dumps({"source": "Free Music Archive", "source_url": "https://freemusicarchive.org/",
                                       "license": item["license"], **item}) + "\n")
    print(f"Wrote {len(selected)} licensed corpus records to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()