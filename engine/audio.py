"""Load songs and reject ones that cannot be analysed."""
import numpy as np
import soundfile as sf

MIN_AUDIBLE_SECONDS = 10.0
MAX_SECONDS = 20 * 60
BLOCK_SECONDS = 0.4
SILENCE_DBFS = -60.0


class AudioError(ValueError):
    """The song cannot be used; the message says why and is safe to show."""


def load_audio(path):
    try:
        info = sf.info(str(path))
        if info.frames > MAX_SECONDS * info.samplerate:
            raise AudioError("The song is longer than 20 minutes. Upload a shorter file.")
        audio, rate = sf.read(str(path), dtype="float64", always_2d=True)
    except (sf.LibsndfileError, OSError) as error:
        raise AudioError("Could not decode this file as audio. Export it as WAV or FLAC and try again.") from error
    check_audio(audio, rate)
    return audio, rate


def check_audio(audio, rate):
    if audio.shape[1] > 2:
        raise AudioError(f"The file has {audio.shape[1]} channels. Upload a mono or stereo mix.")
    if not np.isfinite(audio).all():
        raise AudioError("The file contains invalid samples. Export it again and retry.")
    block = int(round(BLOCK_SECONDS * rate))
    count = len(audio) // block
    power = np.zeros(count)
    for channel in audio[:count * block].T:
        power += np.square(channel).reshape(count, block).mean(axis=1) / audio.shape[1]
    audible = int((power > 10 ** (SILENCE_DBFS / 10)).sum())
    if not audible:
        raise AudioError("The file is silent.")
    if audible < round(MIN_AUDIBLE_SECONDS / BLOCK_SECONDS):
        raise AudioError("The file has less than 10 seconds of audible audio. Upload a longer section.")
