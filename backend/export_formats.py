import os
import tempfile

import numpy as np
import soundfile as sf


def export_audio(source_path, format_name):
    audio, sample_rate = sf.read(source_path)
    format_name = format_name.lower()
    extension = {"wav16": "wav", "wav24": "wav", "flac": "flac", "mid-side": "wav"}.get(format_name)
    if not extension:
        if format_name == "mp3":
            raise ValueError("MP3 export requires ffmpeg or pydub to be installed")
        raise ValueError(f"Unsupported export format: {format_name}")

    if format_name == "mid-side" and audio.ndim == 2 and audio.shape[1] >= 2:
        audio = np.column_stack(((audio[:, 0] + audio[:, 1]) / 2, (audio[:, 0] - audio[:, 1]) / 2))

    output = tempfile.NamedTemporaryFile(delete=False, suffix=f".{extension}")
    output.close()
    subtype = {"wav16": "PCM_16", "wav24": "PCM_24"}.get(format_name)
    sf.write(output.name, audio, sample_rate, format="FLAC" if format_name == "flac" else "WAV", subtype=subtype)
    return output.name, extension