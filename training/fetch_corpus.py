"""Download 45-second excerpts of Creative Commons tracks for the 20 genres.

Source: MTG-Jamendo (metadata CC BY-NC-SA 4.0; non-commercial research use only),
through the Opus copy on Hugging Face. Excerpts are cut from the middle of each
track with HTTP range requests, so whole archives are never downloaded.
Re-running resumes: the archive index and finished excerpts are reused.
"""
import argparse
import csv
import io
import json
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests
import soundfile as sf

from engine.genres import GENRE_IDS, genre_for_tags
from training.corpus import MANIFEST, ROOT, apply_caps, parse_licences, write_manifest

METADATA = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master"
AUDIO = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/resolve/main/data/{}.tar"
ARCHIVES = [f"train/{n}" for n in range(200)] + [f"val/{n}" for n in range(22)]
CACHE = ROOT / "corpus" / "cache"
AUDIO_DIR = ROOT / "corpus" / "jamendo"
EXCERPT_SECONDS = 45
MIN_SECONDS = 20
_local = threading.local()
_signed, _signed_lock = {}, threading.Lock()


def session():
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def signed_url(archive, refresh=False):
    """Resolve an archive once; the signed address then serves every range request."""
    with _signed_lock:
        if refresh or archive not in _signed:
            response = session().get(AUDIO.format(archive), headers={"Range": "bytes=0-0"}, timeout=30)
            response.raise_for_status()
            _signed[archive] = response.url
        return _signed[archive]


def read_range(archive, start, length):
    for attempt in range(6):
        try:
            response = session().get(signed_url(archive, refresh=attempt > 1),
                                     headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=60)
            if response.status_code == 416:
                return b""
            if response.status_code == 206:
                return response.content
        except requests.RequestException:
            pass
        time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Could not read {archive} at {start}")


def index_archive(archive):
    """List {track_id: [archive, offset, size]} by hopping between tar headers."""
    found, position = {}, 0
    while True:
        block = read_range(archive, position, 1536)
        if len(block) < 512 or not block[:100].strip(b"\0"):
            return found
        size = int(block[124:135], 8)
        if block[156:157] == b"x":  # extended header: the real header follows its data
            skip = 512 + (size + 511) // 512 * 512
            position, block = position + skip, block[skip:]
            if len(block) < 512:
                continue
            size = int(block[124:135], 8)
        name = block[:100].split(b"\0")[0].decode()
        if name.endswith(".opus"):
            found[name.rsplit("/")[-1][:-5]] = [archive, position + 512, size]
        position += 512 + (size + 511) // 512 * 512


def cached_text(name, url):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_text(encoding="utf-8")


def cached_archive_index(archive):
    path = CACHE / "index" / (archive.replace("/", "_") + ".json")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(index_archive(archive)))
        os.replace(temporary, path)
    return json.loads(path.read_text())


def load_index(workers):
    index = {}
    with ThreadPoolExecutor(workers) as pool:
        for count, part in enumerate(pool.map(cached_archive_index, ARCHIVES), 1):
            index.update(part)
            if count % 20 == 0:
                print(f"indexed {count}/{len(ARCHIVES)} archives, {len(index)} tracks", flush=True)
    return index


def excerpt(location, duration):
    """Opus headers plus whole Ogg pages covering the middle of the track."""
    archive, offset, size = location
    head = read_range(archive, offset, min(size, 16384))
    pages, at = [], head.find(b"OggS")
    while at >= 0 and len(pages) < 3:
        pages.append(at)
        at = head.find(b"OggS", at + 4)
    if len(pages) < 3:
        raise ValueError("Ogg headers not found")
    length = int(size * (EXCERPT_SECONDS + 1) / max(duration, 1))
    if length >= size:
        data = read_range(archive, offset, size)
    else:
        middle = read_range(archive, offset + (size - length) // 2, length)
        first, last = middle.find(b"OggS"), middle.rfind(b"OggS")
        if first < 0 or last <= first:
            raise ValueError("no complete Ogg page in excerpt")
        data = head[:pages[2]] + middle[first:last]
    info = sf.info(io.BytesIO(data))
    if info.frames / info.samplerate < MIN_SECONDS:
        raise ValueError("excerpt too short")
    return data


def fetch(track, location):
    path = ROOT / track["path"]
    if path.exists():
        return track
    try:
        data = excerpt(location, track["duration"])
    except (ValueError, RuntimeError, sf.LibsndfileError) as error:
        logging.warning("Skipped track %s: %s", track["track_id"], error)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return track


def candidates(index):
    licences = parse_licences(cached_text("audio_licenses.txt", f"{METADATA}/audio_licenses.txt"))
    rows = csv.reader(io.StringIO(cached_text("genre.tsv", f"{METADATA}/data/autotagging_genre.tsv")),
                      delimiter="\t", quoting=csv.QUOTE_NONE)
    next(rows)
    for track, artist, _album, path, duration, *tags in rows:
        track_id = path.split("/")[-1].removesuffix(".mp3")
        genre = genre_for_tags(tag.removeprefix("genre---") for tag in tags)
        if genre and track_id in index and float(duration) >= MIN_SECONDS:
            yield {"track_id": track_id, "artist_id": artist, "source": "MTG-Jamendo", "genre": genre,
                   "path": f"corpus/jamendo/{genre}/{track_id}.opus", "duration": float(duration),
                   **licences.get(track_id, {"title": "", "artist": "", "source_url": "", "license": ""})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-genre", type=int, default=900)
    parser.add_argument("--per-artist", type=int, default=12)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    index = load_index(2 * args.workers)  # header reads are tiny
    chosen = apply_caps(candidates(index), args.per_artist, args.per_genre, seed=0)
    print(f"fetching {len(chosen)} excerpts", flush=True)
    kept = []
    with ThreadPoolExecutor(args.workers) as pool:
        for count, track in enumerate(pool.map(lambda t: fetch(t, index[t["track_id"]]), chosen), 1):
            if track:
                kept.append(track)
            if count % 1000 == 0:
                print(f"fetched {count}/{len(chosen)}", flush=True)
    rejected = write_manifest(kept)
    accepted = Counter(t["genre"] for t in kept)
    accepted.subtract(Counter(t["genre"] for t in kept if t["track_id"] in {r[0] for r in rejected}))
    print(f"accepted {len(kept) - len(rejected)}, excluded {len(rejected)} -> {MANIFEST}")
    for genre in GENRE_IDS:
        print(f"  {genre:20s}{accepted[genre]}")


if __name__ == "__main__":
    main()
