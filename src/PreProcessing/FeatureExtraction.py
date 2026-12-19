from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .MFCC import MFCC
from .Spectrogram import Spectrogram


class FeatureExtractor:
    def __init__(self, batch_size=16, mfcc_n_fft=MFCC.N_FFT, mfcc_hop_length=MFCC.HOP_LENGTH):
        self.batch_size = batch_size
        # MFCC window and hop, e.g. MFCC.LIBROSA_N_FFT / MFCC.LIBROSA_HOP_LENGTH for the original
        # setting, or MFCC.REPO_N_FFT / MFCC.REPO_HOP_LENGTH for the CA-MSER repo's.
        self.mfcc_n_fft = mfcc_n_fft
        self.mfcc_hop_length = mfcc_hop_length
        # Number of MFCC frames; the Bi-LSTM's FC layer must be built with this.
        self.mfcc_time_steps = MFCC.time_steps(mfcc_hop_length)

    @staticmethod
    def standardize(x, dims):
        # Per-sample zero-mean / unit-variance normalization.
        # Assumption (not in the paper): raw log-spectrogram and MFCC values range
        # into the hundreds, which makes training unstable without scaling.
        return (x - x.mean(dim=dims, keepdim=True)) / (x.std(dim=dims, keepdim=True) + 1e-6)

    @staticmethod
    def final_collate(batch, n_freq_bins=200, mfcc_n_fft=MFCC.N_FFT, mfcc_hop_length=MFCC.HOP_LENGTH):
        """Returns (spectrogram, mfcc, waveform, label) for the SAME samples."""
        waveforms, labels = zip(*batch)

        # Spectrogram -> CNN input [B, 3, n_freq_bins, 301]
        spec = torch.stack([Spectrogram.waveform_to_log_spectrogram(w, n_freq_bins) for w in waveforms])
        spec = FeatureExtractor.standardize(spec, dims=(1, 2))
        spec = spec.unsqueeze(1).repeat(1, 3, 1, 1)

        # MFCC -> Bi-LSTM input [B, time, 40]
        mfccs, _ = MFCC.mfcc_collate(batch, n_fft=mfcc_n_fft, hop_length=mfcc_hop_length)
        mfcc = torch.from_numpy(np.stack(mfccs)).float().transpose(1, 2).contiguous()
        mfcc = FeatureExtractor.standardize(mfcc, dims=1)

        # Raw waveform -> wav2vec2 input [B, 48000]
        # wav2vec2-base expects each waveform normalized to zero mean, unit variance.
        wave = FeatureExtractor.standardize(torch.stack(waveforms), dims=1)

        y = torch.tensor(labels, dtype=torch.long)
        return spec, mfcc, wave, y

    def precompute(self, subset, n_freq_bins=200):
        """Compute spectrogram, MFCC and waveform ONCE for every sample, and keep them in memory."""
        collate_fn = partial(FeatureExtractor.final_collate, n_freq_bins=n_freq_bins,
                             mfcc_n_fft=self.mfcc_n_fft, mfcc_hop_length=self.mfcc_hop_length)
        loader = DataLoader(subset, batch_size=64, shuffle=False, collate_fn=collate_fn)
        specs, mfccs, waves, ys = [], [], [], []
        for spec, mfcc, wave, y in loader:
            specs.append(spec[:, :1].half())  # keep 1 of the 3 identical channels, float16 to save RAM
            mfccs.append(mfcc)
            waves.append(wave)
            ys.append(y)
        return TensorDataset(torch.cat(specs), torch.cat(mfccs), torch.cat(waves), torch.cat(ys))

    @staticmethod
    def to_model_inputs(spec, mfcc, wave, y, device):
        """Undo the memory savings of precompute: float32, 3 channels, on the device."""
        spec = spec.to(device).float().repeat(1, 3, 1, 1)
        return spec, mfcc.to(device), wave.to(device), y.to(device)

    def create_loaders(self, train_dataset, val_dataset, test_dataset, n_freq_bins=200):
        """Precompute all features, then build loaders that only read them from memory."""
        train_loader = DataLoader(self.precompute(train_dataset, n_freq_bins), batch_size=self.batch_size, shuffle=True, pin_memory=True)
        val_loader = DataLoader(self.precompute(val_dataset, n_freq_bins), batch_size=self.batch_size, shuffle=False, pin_memory=True)
        test_loader = DataLoader(self.precompute(test_dataset, n_freq_bins), batch_size=self.batch_size, shuffle=False, pin_memory=True)

        spec, mfcc, wave, y = next(iter(train_loader))
        print("features precomputed")
        print(f"Spectrogram: {spec.shape} (1 channel, float16; expanded to 3 channels before the model)")
        print(f"MFCC:        {mfcc.shape}")
        print(f"Waveform:    {wave.shape}")
        print(f"Labels:      {y.shape}")

        return train_loader, val_loader, test_loader
