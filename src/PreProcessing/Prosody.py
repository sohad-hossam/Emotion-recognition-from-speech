import librosa
import numpy as np

from .MFCC import MFCC


class Prosody:
    """Prosody features per frame (enhancement, not in the paper): how the voice moves, not what it says.

    5 values per 10 ms frame, on the same frames as the MFCCs, so they can be added to the Bi-LSTM's input:
        0  pitch         log2(F0 / 150 Hz): 0 = 150 Hz, +1 = one octave higher (0 in pauses)
        1  speech        1 where there is speech, 0 in pauses
        2  loudness      frame energy in dB, scaled
        3  pitch change  how fast the pitch rises or falls (0 in pauses)
        4  loud change   how fast the loudness rises or falls

    Normalisation: one fixed scale per feature for all clips, NOT per clip. Per-clip normalisation (as for the
    MFCCs) would erase what prosody carries: that a clip is loud, high, or varies a lot.
    The added silence stays exactly 0 in all 5 values, so attention pooling still ignores it.
    """

    N_FEATURES = 5
    F0_MIN, F0_MAX = 65, 500   # Hz, covers male and female voices
    SPEECH_DB = 30             # a frame is speech if it is at most 30 dB below the clip's loudest frame

    # Fixed scales measured on 300 training clips (speech frames), so the values have about mean 0 and spread 1
    LOUDNESS_MEAN_DB, LOUDNESS_STD_DB = -37, 10
    PITCH_CHANGE_SCALE = 0.27  # octaves per frame
    LOUD_CHANGE_SCALE = 1.5    # dB per frame

    @staticmethod
    def compute(waveform, length):
        """waveform: 1-D numpy array (3 s, silence padded); length: samples of speech. Returns [5, 301]."""
        y = waveform.astype(np.float32)
        hop = MFCC.HOP_LENGTH
        loudness = 20 * np.log10(librosa.feature.rms(y=y, frame_length=MFCC.N_FFT, hop_length=hop)[0] + 1e-5)  # dB
        speech = (loudness > loudness.max() - Prosody.SPEECH_DB).astype(np.float32)

        # YIN: fast pitch estimate. (pYIN would also mark voiceless sounds, but is too slow to run every epoch.)
        f0 = librosa.yin(y, fmin=Prosody.F0_MIN, fmax=Prosody.F0_MAX, sr=MFCC.SAMPLE_RATE, frame_length=1024, hop_length=hop)
        pitch = np.log2(f0 / 150)

        # For the pitch change only: fill the pauses with the neighbouring pitch, so the step between
        # "pitch" and "pause = 0" is not mistaken for a sudden pitch jump.
        frames = np.arange(len(pitch))
        filled = np.interp(frames, frames[speech > 0], pitch[speech > 0]) if speech.any() else pitch

        features = np.stack([
            pitch * speech,
            speech,
            (loudness - Prosody.LOUDNESS_MEAN_DB) / Prosody.LOUDNESS_STD_DB,
            np.gradient(filled) / Prosody.PITCH_CHANGE_SCALE * speech,
            np.gradient(loudness) / Prosody.LOUD_CHANGE_SCALE,
        ]).astype(np.float32)
        features[:, MFCC.time_steps(hop, length):] = 0  # the added silence
        return features
