import librosa
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset


class AugmentedDataset(Dataset):
    """The same clips and labels as `base`, with a small random pitch and/or speed change.

    every_epoch=False: each clip always gets the same change.
    every_epoch=True:  a new change is drawn every time a clip is read. This needs
                       create_loaders(precompute_train=False), otherwise it is read only once.
    Use it for training data only.
    """

    SAMPLE_RATE = 16_000
    MAX_SEMITONES = 2          # pitch: up to 2 semitones up or down
    SPEED_RANGE = (0.9, 1.1)   # speed: up to 10% slower or faster

    def __init__(self, base, pitch=True, speed=True, seed=42, every_epoch=False):
        self.base = base
        self.pitch = pitch   # False: keep the original pitch
        self.speed = speed   # False: keep the original speed
        self.seed = seed
        self.every_epoch = every_epoch

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        waveform, label = self.base[index]
        if self.every_epoch:
            # New numbers on every read. PyTorch seeds each DataLoader worker differently.
            rng = np.random.default_rng(torch.randint(2**63 - 1, (1,)).item())
        else:
            # One generator per clip, so every run creates the same augmented data.
            rng = np.random.default_rng([self.seed, index])
        # Always draw both values, so a clip gets the same changes whichever switches are on.
        n_steps = rng.uniform(-self.MAX_SEMITONES, self.MAX_SEMITONES)
        rate = rng.uniform(*self.SPEED_RANGE)

        x = waveform.numpy()
        if self.pitch:
            x = librosa.effects.pitch_shift(x, sr=self.SAMPLE_RATE, n_steps=n_steps)
        if self.speed:
            x = librosa.effects.time_stretch(x, rate=rate)
        # The speed change alters the length; pad or cut back to the original 3 seconds.
        x = librosa.util.fix_length(x, size=len(waveform))

        return torch.from_numpy(x).float(), label


def add_augmented_copy(train_dataset, pitch=True, speed=True, every_epoch=False):
    """Original training clips + one augmented copy of each (twice the size).

    every_epoch=True: the augmented copy is different in every epoch.
    """
    return ConcatDataset([train_dataset, AugmentedDataset(train_dataset, pitch=pitch, speed=speed, every_epoch=every_epoch)])
