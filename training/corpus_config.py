from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_ROOT = PROJECT_ROOT / "corpus"
MANIFEST_PATH = CORPUS_ROOT / "manifest.jsonl"

# These are production families, not artist imitations. They let the experts learn
# useful tonal/dynamic decisions without making claims about a specific artist.
STYLE_FAMILIES = {
    "hiphop": {"low": 2.5, "mid": 1.0, "high": 0.0, "target_lufs": -12.0},
    "edm": {"low": 4.5, "mid": 0.0, "high": 2.0, "target_lufs": -10.0},
    "acoustic": {"low": 0.5, "mid": 1.5, "high": 1.0, "target_lufs": -16.0},
    "metal": {"low": 2.0, "mid": 1.5, "high": 1.5, "target_lufs": -11.0},
    "indie": {"low": 1.0, "mid": 2.5, "high": 1.0, "target_lufs": -12.0},
    "soul": {"low": 2.5, "mid": 2.0, "high": 0.5, "target_lufs": -13.0},
    "ambient": {"low": 1.0, "mid": -1.0, "high": 2.0, "target_lufs": -16.0},
    "lofi": {"low": 2.0, "mid": -1.0, "high": -2.0, "target_lufs": -14.0},
}

GENRE_ALIASES = {
    "hip-hop": "hiphop", "rap": "hiphop", "rnb": "soul", "r&b": "soul",
    "electronic": "edm", "dance": "edm", "rock": "indie", "indie rock": "indie",
    "classical": "ambient", "soundtrack": "ambient", "folk": "acoustic",
}


def normalize_family(label):
    value = label.strip().lower()
    return GENRE_ALIASES.get(value, value if value in STYLE_FAMILIES else "indie")