"""The 20 supported genres and how source tags map to them."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Genre:
    id: str
    name: str
    tier: int  # 0 scarce, 1 specific, 2 broad
    tags: tuple[str, ...]


# Order is part of the released model: it is the order of the output layer.
GENRES = (
    Genre("pop", "Pop", 2, ("pop", "electropop", "synthpop")),
    Genre("rock", "Rock", 2, ("rock", "hardrock", "classicrock", "rocknroll", "grunge")),
    Genre("hip_hop", "Hip-Hop", 1, ("hiphop", "rap")),
    Genre("rnb_soul", "R&B / Soul", 0, ("rnb", "soul")),
    Genre("house", "House", 1, ("house", "deephouse")),
    Genre("techno", "Techno", 1, ("techno",)),
    Genre("trance", "Trance", 1, ("trance",)),
    Genre("drum_and_bass", "Drum & Bass", 0, ("drumnbass",)),
    Genre("ambient", "Ambient", 2, ("ambient", "darkambient")),
    Genre("metal", "Metal", 1, ("metal", "heavymetal")),
    Genre("punk", "Punk", 0, ("punkrock",)),
    Genre("indie_alternative", "Indie / Alternative", 2, ("indie", "alternative", "alternativerock")),
    Genre("folk_acoustic", "Folk / Acoustic", 1, ("folk", "singersongwriter")),
    Genre("country", "Country", 0, ("country",)),
    Genre("jazz", "Jazz", 1, ("jazz", "swing", "bossanova")),
    Genre("blues", "Blues", 1, ("blues", "bluesrock")),
    Genre("classical", "Classical", 1, ("classical",)),
    Genre("reggae_dub", "Reggae / Dub", 1, ("reggae", "dub", "ska")),
    Genre("latin", "Latin", 0, ("latin",)),
    Genre("funk_disco", "Funk / Disco", 1, ("funk", "disco")),
)
GENRE_IDS = tuple(genre.id for genre in GENRES)
GENRE_NAMES = {genre.id: genre.name for genre in GENRES}
_BY_TAG = {tag: genre for genre in GENRES for tag in genre.tags}


def genre_for_tags(tags):
    """Label a multi-tag track, or None when the tags do not settle on one genre."""
    return primary_genre(genres_for_tags(tags))


def genres_for_tags(tags):
    """Every supported genre a track is tagged with, in output-layer order."""
    found = {_BY_TAG[tag].id for tag in tags if tag in _BY_TAG}
    return [genre for genre in GENRE_IDS if genre in found]


def primary_genre(genre_ids):
    """The one genre in the most specific tier, or None when several or none qualify."""
    matches = [genre for genre in GENRES if genre.id in genre_ids]
    tier = min((genre.tier for genre in matches), default=None)
    best = [genre.id for genre in matches if genre.tier == tier]
    return best[0] if len(best) == 1 else None


def require_genre(genre_id):
    if genre_id not in GENRE_NAMES:
        raise ValueError(f"Unsupported genre '{genre_id}'. Supported genres: {', '.join(GENRE_IDS)}")
    return genre_id
