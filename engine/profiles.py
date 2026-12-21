"""Genre standards: the median and spread of measured reference tracks."""
import json
import os
from pathlib import Path

import numpy as np

MIN_TRACKS = 50


class ProfileShortfall(ValueError):
    pass


def _spread(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    p25, median, p75 = np.percentile(values, [25, 50, 75])
    return {"median": float(median), "p25": float(p25), "p75": float(p75)}


def _summarise(measurements, source):
    return {
        **{key: _spread([m[key] for m in measurements]) for key in ("loudness", "peak_to_loudness", "width")},
        "tonal": [_spread(band) for band in zip(*(m["tonal"] for m in measurements))],
        "tracks": len(measurements), "source": source,
    }


def build_profile(measurements, source):
    if len(measurements) < MIN_TRACKS:
        raise ProfileShortfall(f"{len(measurements)} of {MIN_TRACKS} reference tracks available")
    return _summarise(measurements, source)


def profile_from_reference(measurement):
    """A single song used as the target for reference matching."""
    return _summarise([measurement], "reference track")


def save_profiles(profiles, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(profiles, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def load_profiles(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
