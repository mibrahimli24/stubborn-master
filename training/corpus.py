"""Rules for what may enter the training corpus, and the manifest that records it."""
import json
import logging
import os
import random
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from engine.genres import require_genre

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "corpus" / "manifest.jsonl"
EXTRA = ROOT / "corpus" / "extra.jsonl"  # training only: never part of validation, test or genre standards
REQUIRED_FIELDS = ("track_id", "artist_id", "title", "artist", "source", "source_url", "license", "genre", "path")
log = logging.getLogger(__name__)


def licence_allowed(url):
    """Any Creative Commons licence or public-domain dedication (non-commercial project)."""
    parsed = urlparse(url or "")
    return parsed.hostname in {"creativecommons.org", "www.creativecommons.org"} and \
        parsed.path.startswith(("/licenses/", "/publicdomain/"))


def parse_licences(text):
    """Parse MTG-Jamendo's audio_licenses.txt into {track_id: attribution}."""
    entries = {}
    for block in re.split(r"\r?\n\s*\r?\n", text):
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        credit = re.match(r"(.*) by (.*) from Jamendo: (\S+)$", " ".join(lines[1:-1]))
        licence = re.search(r"https?://\S+$", lines[-1])
        if credit and licence:
            entries[Path(lines[0]).stem] = {"title": credit[1], "artist": credit[2],
                                            "source_url": credit[3], "license": licence[0]}
    return entries


def rejection_reason(track):
    missing = [field for field in REQUIRED_FIELDS if not track.get(field)]
    if missing and missing != ["license"]:
        return f"missing {', '.join(missing)}"
    if not licence_allowed(track.get("license")):
        return f"licence not permitted: {track.get('license') or 'none given'}"
    try:
        require_genre(track["genre"])
    except ValueError as error:
        return str(error)
    return None


def apply_caps(tracks, per_artist, per_genre, seed):
    """Limit any one artist's or genre's share of the corpus."""
    shuffled = sorted(tracks, key=lambda t: t["track_id"])
    random.Random(seed).shuffle(shuffled)
    artists, genres, kept = Counter(), Counter(), []
    for track in shuffled:
        artist = (track["genre"], track["artist_id"])
        if artists[artist] < per_artist and genres[track["genre"]] < per_genre:
            artists[artist] += 1
            genres[track["genre"]] += 1
            kept.append(track)
    return kept


def choose_extra(tracks, held_out_artists, used, per_artist, per_genre, seed):
    """Unused tracks by artists outside validation and test, until each genre has per_genre more."""
    shuffled = sorted(tracks, key=lambda t: t["track_id"])
    random.Random(seed).shuffle(shuffled)
    artists, genres, kept = Counter(), Counter(), []
    for track in shuffled:
        if track["track_id"] in used or track["artist_id"] in held_out_artists or artists[track["artist_id"]] >= per_artist:
            continue
        if any(genres[genre] < per_genre for genre in track["genres"]):
            artists[track["artist_id"]] += 1
            genres.update(track["genres"])
            kept.append(track)
    return kept


def write_manifest(tracks, path=MANIFEST):
    """Write accepted tracks atomically; return [(track_id, reason)] for the rest."""
    path, accepted, rejected = Path(path), [], []
    for track in tracks:
        reason = rejection_reason(track)
        if reason:
            log.warning("Excluded track %s: %s", track.get("track_id"), reason)
            rejected.append((track.get("track_id"), reason))
        else:
            accepted.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        for track in accepted:
            handle.write(json.dumps(track, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
    return rejected


def read_manifest(path=MANIFEST):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
