"""Convert a finished 24-bit master to a download format."""
import os

import numpy as np
import soundfile as sf

FORMATS = {"wav24": ("wav", "WAV", "PCM_24"), "wav16": ("wav", "WAV", "PCM_16"),
           "flac": ("flac", "FLAC", "PCM_24"), "mid-side": ("wav", "WAV", "PCM_24")}


def export(master_path, format_name):
    """Return the path of the requested version, creating it beside the master."""
    if format_name not in FORMATS:
        raise ValueError(f"Unsupported format. Choose one of: {', '.join(FORMATS)}")
    if format_name == "wav24":
        return master_path
    extension, container, subtype = FORMATS[format_name]
    output = master_path.with_name(f"master_{format_name}.{extension}")
    audio, rate = sf.read(str(master_path), always_2d=True)
    if format_name == "mid-side":
        if audio.shape[1] < 2:
            raise ValueError("Mid-side export needs a stereo master")
        audio = np.column_stack([audio.sum(axis=1) / 2, (audio[:, 0] - audio[:, 1]) / 2])
    if subtype == "PCM_16":
        random = np.random.default_rng(0)
        audio = audio + (random.random(audio.shape) - random.random(audio.shape)) / 32768  # triangular dither
    temporary = output.with_suffix(".part")
    sf.write(str(temporary), np.clip(audio, -1, 1), rate, format=container, subtype=subtype)
    os.replace(temporary, output)
    return output
