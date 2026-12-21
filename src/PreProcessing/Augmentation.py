import librosa
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from .FeatureExtraction import speech_length


class AugmentedDataset(Dataset):
    """The same clips and labels as `base`, with small random pitch, speed and/or noise changes.

    every_epoch=False: each clip always gets the same change.
    every_epoch=True:  a new change is drawn every time a clip is read. This needs
                       create_loaders(precompute_train=False), otherwise it is read only once.
    Use it for training data only.
    """

    SAMPLE_RATE = 16_000
    MAX_SEMITONES = 2          # pitch: up to 2 semitones up or down
    SPEED_RANGE = (0.9, 1.1)   # speed: up to 10% slower or faster
    NOISE_SNR_DB = (15, 30)    # noise: how far below the clip's volume, in dB

    def __init__(self, base, pitch=True, speed=True, seed=42, every_epoch=False,
                 pitch_p=1.0, speed_p=1.0, noise_p=0.0):
        self.base = base
        self.pitch = pitch   # False: keep the original pitch
        self.speed = speed   # False: keep the original speed
        self.seed = seed
        self.every_epoch = every_epoch
        # Chance of each change per clip: 1.0 = always, 0.0 = never.
        self.pitch_p = pitch_p
        self.speed_p = speed_p
        self.noise_p = noise_p

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        # index can be (index, voice_seed) from Dataset.ActorEmotionBatches: clips with the same voice_seed (one actor
        # in one batch) get the same pitch / speed change, so they still sound like one voice. Noise stays per clip.
        voice_seed = None
        if isinstance(index, tuple):
            index, voice_seed = index
        waveform, label, *speaker = self.base[index]  # speaker: only with WithSpeaker / WithActorIndex
        if self.every_epoch:
            # New numbers on every read. PyTorch seeds each DataLoader worker differently.
            rng = np.random.default_rng(torch.randint(2**63 - 1, (1,)).item())
        else:
            # One generator per clip, so every run creates the same augmented data.
            rng = np.random.default_rng([self.seed, index])
        if voice_seed is None:
            # Always draw both values, so a clip gets the same changes whichever switches are on.
            n_steps = rng.uniform(-self.MAX_SEMITONES, self.MAX_SEMITONES)
            rate = rng.uniform(*self.SPEED_RANGE)

            # One separate draw per change, so a clip can get any mix of them, or none.
            do_pitch, do_speed, do_noise = rng.random(3) < (self.pitch_p, self.speed_p, self.noise_p)
        else:
            voice = np.random.default_rng(voice_seed)
            n_steps = voice.uniform(-self.MAX_SEMITONES, self.MAX_SEMITONES)
            rate = voice.uniform(*self.SPEED_RANGE)
            do_pitch, do_speed = voice.random(2) < (self.pitch_p, self.speed_p)
            do_noise = rng.random() < self.noise_p

        x = waveform.numpy()
        length = speech_length(waveform)  # where the speech ends and the added silence starts
        if self.pitch and do_pitch:
            x = librosa.effects.pitch_shift(x, sr=self.SAMPLE_RATE, n_steps=n_steps)
        if self.speed and do_speed:
            x = librosa.effects.time_stretch(x, rate=rate)
            length = min(int(np.ceil(length / rate)), len(waveform))
        # The speed change alters the length; pad or cut back to the original 3 seconds.
        x = librosa.util.fix_length(x, size=len(waveform))
        if do_noise:
            # Noise relative to the speech's volume: 15 dB = noticeable, 30 dB = very light.
            snr_db = rng.uniform(*self.NOISE_SNR_DB)
            noise_level = np.sqrt(np.mean(x[:length] ** 2)) / 10 ** (snr_db / 20)
            x = x + rng.normal(0, noise_level, size=len(x))
        # Keep the added silence exactly 0, as in the original clips.
        x = np.where(np.arange(len(x)) < length, x, 0)

        return torch.from_numpy(x).float(), label, *speaker


def add_augmented_copy(train_dataset, pitch=True, speed=True, every_epoch=False):
    """Original training clips + one augmented copy of each (twice the size).

    every_epoch=True: the augmented copy is different in every epoch.
    """
    return ConcatDataset([train_dataset, AugmentedDataset(train_dataset, pitch=pitch, speed=speed, every_epoch=every_epoch)])
