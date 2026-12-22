"""US-5: licence control, labelling and manifest integrity."""
import json

import pytest

from engine.genres import GENRES, genre_for_tags, genres_for_tags, require_genre
from training import corpus


def track(**changes):
    base = dict(track_id="1", artist_id="a", title="T", artist="A", source="MTG-Jamendo",
                source_url="http://www.jamendo.com/track/1",
                license="http://creativecommons.org/licenses/by-nc-sa/3.0/", genre="rock", path="corpus/x.opus")
    return {**base, **changes}


def test_exactly_twenty_genres_and_no_shared_tags():
    assert len(GENRES) == 20 and len({g.id for g in GENRES}) == 20
    tags = [tag for g in GENRES for tag in g.tags]
    assert len(tags) == len(set(tags))


@pytest.mark.parametrize("tags,expected", [
    (["metal"], "metal"),
    (["rock", "metal"], "metal"),            # specific beats broad
    (["folk", "country"], "country"),        # scarce beats specific
    (["house", "techno"], None),             # two in the same tier
    (["pop", "rock"], None),
    (["electronic"], None),                  # tag outside the taxonomy
    ([], None),
])
def test_label_rule(tags, expected):
    assert genre_for_tags(tags) == expected


def test_unknown_genre_lists_supported_ones():
    with pytest.raises(ValueError) as error:
        require_genre("polka")
    assert "polka" in str(error.value) and "drum_and_bass" in str(error.value)


@pytest.mark.parametrize("licence,ok", [
    ("http://creativecommons.org/licenses/by/3.0/", True),
    ("https://creativecommons.org/licenses/by-nc-nd/2.0/", True),
    ("http://creativecommons.org/publicdomain/zero/1.0/", True),
    ("http://artlibre.org/licence/lal", False),
    ("All rights reserved", False),
    ("http://creativecommons.org.evil.test/licenses/by/3.0/", False),
    ("", False), (None, False),
])
def test_licence_allow_list(licence, ok):
    assert corpus.licence_allowed(licence) is ok


def test_accepted_track_is_stored_with_all_fields(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    assert corpus.write_manifest([track()], manifest) == []
    assert json.loads(manifest.read_text(encoding="utf-8")) == track()


@pytest.mark.parametrize("changes,reason", [
    ({"license": ""}, "licence"), ({"license": "All rights reserved"}, "licence"),
    ({"artist_id": ""}, "artist_id"), ({"genre": "polka"}, "polka"),
])
def test_rejected_track_is_excluded_with_reason(tmp_path, caplog, changes, reason):
    manifest = tmp_path / "manifest.jsonl"
    rejected = corpus.write_manifest([track(track_id="bad", **changes), track()], manifest)
    assert [r[0] for r in rejected] == ["bad"] and reason in rejected[0][1]
    assert "bad" in caplog.text and reason in caplog.text
    assert [t["track_id"] for t in corpus.read_manifest(manifest)] == ["1"]


def test_caps_per_artist_and_genre():
    tracks = [track(track_id=str(i), artist_id=str(i // 13)) for i in range(26)]
    assert len(corpus.apply_caps(tracks, per_artist=12, per_genre=900, seed=0)) == 24
    assert len(corpus.apply_caps(tracks, per_artist=13, per_genre=25, seed=0)) == 25
    assert corpus.apply_caps([], per_artist=12, per_genre=900, seed=0) == []


def test_licence_file_parser():
    text = ("14/214.mp3\nIntro by chiante by David TMX from Jamendo: http://www.jamendo.com/track/214\n"
            "Available under a X license: http://creativecommons.org/licenses/by-nc-sa/2.0/\n\n")
    assert corpus.parse_licences(text) == {"214": {
        "title": "Intro by chiante", "artist": "David TMX", "source_url": "http://www.jamendo.com/track/214",
        "license": "http://creativecommons.org/licenses/by-nc-sa/2.0/"}}


def test_archive_index_is_saved_and_reused(tmp_path, monkeypatch):
    from training import fetch_corpus
    calls = []
    monkeypatch.setattr(fetch_corpus, "CACHE", tmp_path / "not" / "created" / "yet")
    monkeypatch.setattr(fetch_corpus, "ARCHIVES", ["train/0", "val/0"])
    monkeypatch.setattr(fetch_corpus, "index_archive", lambda a: calls.append(a) or {a: [a, 1, 2]})
    expected = {"train/0": ["train/0", 1, 2], "val/0": ["val/0", 1, 2]}
    assert fetch_corpus.load_index(2) == expected and fetch_corpus.load_index(2) == expected
    assert sorted(calls) == ["train/0", "val/0"]


def test_every_supported_genre_tag_is_kept():
    assert genres_for_tags(["rap", "electronic", "pop", "hiphop"]) == ["pop", "hip_hop"]
    assert genres_for_tags(["electronic"]) == []


def test_extra_tracks_never_come_from_held_out_artists_or_repeat():
    tracks = [track(track_id=str(i), artist_id=a, genres=["rock"]) for i, a in enumerate(["held", "a", "a", "a", "b"])]
    chosen = corpus.choose_extra(tracks, {"held"}, used={"4"}, per_artist=2, per_genre=10, seed=0)
    assert len(chosen) == 2 and {t["artist_id"] for t in chosen} == {"a"}


def test_extra_tracks_stop_at_the_genre_target_but_still_fill_other_genres():
    tracks = [track(track_id=str(i), artist_id=str(i), genres=["rock"]) for i in range(5)]
    tracks += [track(track_id="both", artist_id="z", genres=["rock", "metal"])]
    chosen = corpus.choose_extra(tracks, set(), set(), per_artist=1, per_genre=3, seed=0)
    assert "both" in {t["track_id"] for t in chosen}
    assert 3 <= len(chosen) <= 4  # rock stops at 3; only the track that also carries metal may exceed it
