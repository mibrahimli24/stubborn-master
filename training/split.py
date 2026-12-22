"""Artist-disjoint train / validation / test splits."""
import random
from collections import defaultdict

PARTS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_SEED = 0  # shared by training and profiles, so profiles never use held-out songs


class SharedArtist(ValueError):
    pass


def make_split(tracks, seed):
    """Assign whole artists to parts, scarcest genre first so every part covers every genre."""
    if not tracks:
        raise ValueError("The corpus is empty. Run python -m training.fetch_corpus first.")
    by_artist = defaultdict(list)
    for track in tracks:
        by_artist[track["artist_id"]].append(track)
    artists_in = defaultdict(set)
    for track in tracks:
        artists_in[track["genre"]].add(track["artist_id"])
    split, part_of = {part: [] for part in PARTS}, {}
    rng = random.Random(seed)
    for genre in sorted(artists_in, key=lambda g: (len(artists_in[g]), g)):
        size = {artist: sum(t["genre"] == genre for t in by_artist[artist]) for artist in artists_in[genre]}
        counts = dict.fromkeys(PARTS, 0)
        for artist in artists_in[genre] & part_of.keys():
            counts[part_of[artist]] += size[artist]
        waiting = sorted(artists_in[genre] - part_of.keys())
        rng.shuffle(waiting)
        for artist in waiting:
            part = min(PARTS, key=lambda p: counts[p] / PARTS[p])
            part_of[artist] = part
            counts[part] += size[artist]
            split[part] += [t["track_id"] for t in by_artist[artist]]
    return {part: sorted(ids) for part, ids in split.items()}


def check_split(split, tracks):
    artist_of = {track["track_id"]: track["artist_id"] for track in tracks}
    seen = {}
    for part, ids in split.items():
        for track_id in ids:
            artist = artist_of[track_id]
            if seen.setdefault(artist, part) != part:
                raise SharedArtist(f"Artist {artist} appears in both {seen[artist]} and {part}. Training refused.")
