import os
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .MFCC import MFCC
from .Prosody import Prosody
from .Spectrogram import Spectrogram


def speech_length(waveform):
    """Number of samples before the silence (exact zeros) that fills a short clip up to 3 seconds."""
    nonzero = torch.nonzero(waveform)
    return int(nonzero[-1]) + 1 if len(nonzero) else len(waveform)


class FeatureExtractor:
    def __init__(self, batch_size=16, mfcc_n_fft=MFCC.N_FFT, mfcc_hop_length=MFCC.HOP_LENGTH, prosody=False,
                 speaker_stats=None):
        self.batch_size = batch_size
        # speaker_stats: from SpeakerStats; every clip's spectrogram and MFCCs are then also normalised by its
        # actor's own mean and std. The clips must then carry their actor index (Dataset.WithActorIndex).
        self.speaker_stats = speaker_stats
        self.prosody = prosody  # True: add the 5 prosody values to every MFCC frame (see Prosody)
        # MFCC window and hop, e.g. MFCC.LIBROSA_N_FFT / MFCC.LIBROSA_HOP_LENGTH for the original
        # setting, or MFCC.REPO_N_FFT / MFCC.REPO_HOP_LENGTH for the CA-MSER repo's.
        self.mfcc_n_fft = mfcc_n_fft
        self.mfcc_hop_length = mfcc_hop_length
        # Number of MFCC frames; the Bi-LSTM's FC layer must be built with this.
        self.mfcc_time_steps = MFCC.time_steps(mfcc_hop_length)

    @staticmethod
    def standardize(x, length, dims):
        """Zero-mean / unit-variance normalization of one clip (time is the last dimension).

        Mean and std come from the first `length` time steps, the speech. The added silence becomes 0,
        so the values do not depend on how much silence a clip has.
        """
        # Assumption (not in the paper): raw log-spectrogram and MFCC values range
        # into the hundreds, which makes training unstable without scaling.
        speech = x[..., :length]
        out = torch.zeros_like(x)
        out[..., :length] = (speech - speech.mean(dim=dims, keepdim=True)) / (speech.std(dim=dims, keepdim=True) + 1e-6)
        return out

    @staticmethod
    def speaker_normalise(x, mean, std, length):
        """x: [features, time], already standardised per clip. The first `length` frames (the speech) become
        (x - the actor's mean) / the actor's std; the added silence stays exactly 0."""
        out = torch.zeros_like(x)
        out[:, :length] = (x[:, :length] - mean.unsqueeze(1)) / (std.unsqueeze(1) + 1e-6)
        return out

    @staticmethod
    def final_collate(batch, n_freq_bins=200, mfcc_n_fft=MFCC.N_FFT, mfcc_hop_length=MFCC.HOP_LENGTH, prosody=False,
                      speaker_stats=None):
        """Returns (spectrogram, mfcc, waveform, label) for the SAME samples, + speaker if the clips carry one.

        prosody=True: 5 prosody values are added to the 40 MFCCs of every frame (Bi-LSTM input 45).
        speaker_stats: the clips carry their actor index (as the 3rd item); spectrogram and MFCC are normalised
        by that actor's statistics, and the index is not returned.
        """
        waveforms, labels, *speakers = zip(*batch)
        standardize = FeatureExtractor.standardize
        lengths = [speech_length(w) for w in waveforms]
        if speaker_stats is not None:
            actor_ids = list(speakers[0])
            speakers = []  # used here only

        # Spectrogram -> CNN input [B, 3, n_freq_bins, 301]
        spec = torch.stack([standardize(Spectrogram.waveform_to_log_spectrogram(w, n_freq_bins),
                                        1 + n // Spectrogram.HOP_LENGTH, dims=(0, 1))
                            for w, n in zip(waveforms, lengths)])
        if speaker_stats is not None:
            spec = torch.stack([FeatureExtractor.speaker_normalise(
                s, speaker_stats["spec_mean"][a], speaker_stats["spec_std"][a], 1 + n // Spectrogram.HOP_LENGTH)
                for s, a, n in zip(spec, actor_ids, lengths)])
        spec = spec.unsqueeze(1).repeat(1, 3, 1, 1)

        # MFCC -> Bi-LSTM input [B, time, 40]
        mfccs, _ = MFCC.mfcc_collate(batch, n_fft=mfcc_n_fft, hop_length=mfcc_hop_length)
        mfcc = torch.stack([standardize(torch.from_numpy(m).float(), MFCC.time_steps(mfcc_hop_length, n), dims=1)
                            for m, n in zip(mfccs, lengths)])
        if speaker_stats is not None:
            mfcc = torch.stack([FeatureExtractor.speaker_normalise(
                m, speaker_stats["mfcc_mean"][a], speaker_stats["mfcc_std"][a], MFCC.time_steps(mfcc_hop_length, n))
                for m, a, n in zip(mfcc, actor_ids, lengths)])
        if prosody:  # fixed scales, not standardised per clip (see Prosody)
            extra = torch.stack([torch.from_numpy(Prosody.compute(w.numpy(), n)) for w, n in zip(waveforms, lengths)])
            mfcc = torch.cat([mfcc, extra], dim=1)  # [B, 45, time]
        mfcc = mfcc.transpose(1, 2).contiguous()

        # Raw waveform -> wav2vec2 input [B, 48000]
        # wav2vec2-base expects each waveform normalized to zero mean, unit variance.
        wave = torch.stack([standardize(w, n, dims=0) for w, n in zip(waveforms, lengths)])

        y = torch.tensor(labels, dtype=torch.long)
        speaker = [torch.tensor(speakers[0], dtype=torch.long)] if speakers else []  # only for speaker-adversarial training
        return spec, mfcc, wave, y, *speaker

    @staticmethod
    def compact_collate(batch, **options):
        """final_collate, but keeps 1 of the 3 identical channels as float16 to save RAM."""
        spec, *rest = FeatureExtractor.final_collate(batch, **options)
        return spec[:, :1].half(), *rest

    @staticmethod
    def numpy_collate(batch, **options):
        """compact_collate as numpy arrays: sending tensors from a worker process can crash on Windows."""
        return tuple(t.numpy() for t in FeatureExtractor.compact_collate(batch, **options))

    def collate_fn(self, n_freq_bins, collate=None):
        """The collate function (default: compact_collate) with this extractor's settings filled in."""
        return partial(collate or FeatureExtractor.compact_collate, n_freq_bins=n_freq_bins,
                       mfcc_n_fft=self.mfcc_n_fft, mfcc_hop_length=self.mfcc_hop_length, prosody=self.prosody,
                       speaker_stats=self.speaker_stats)

    def precompute(self, subset, n_freq_bins=200):
        """Compute spectrogram, MFCC and waveform ONCE for every sample, and keep them in memory."""
        loader = DataLoader(subset, batch_size=64, shuffle=False, collate_fn=self.collate_fn(n_freq_bins))
        parts = list(zip(*loader))  # (all spec batches, all mfcc batches, ...)
        return TensorDataset(*(torch.cat(p) for p in parts))

    @staticmethod
    def to_model_inputs(spec, mfcc, wave, y, device):
        """Undo the memory savings of compact_collate: float32, 3 channels, on the device."""
        # Batches from worker processes are numpy arrays; tensors pass through unchanged.
        spec, mfcc, wave, y = (torch.as_tensor(t) for t in (spec, mfcc, wave, y))
        spec = spec.to(device).float().repeat(1, 3, 1, 1)
        return spec, mfcc.to(device), wave.to(device), y.to(device)

    def create_loaders(self, train_dataset, val_dataset, test_dataset, n_freq_bins=200,
                       precompute_train=True, num_workers=None, seed=42, train_batch_sampler=None):
        """Build the loaders. Validation and test features are always computed once and kept in memory.

        precompute_train=True:  same for training (fast, but every epoch sees identical data).
        precompute_train=False: training clips are read and processed again every epoch, so random
                                augmentation differs each time. num_workers processes share the work.
        seed: fixes the shuffling and (with num_workers > 0) the augmentation, whatever the model is.
        """
        # Own generator: creating a different model cannot change the shuffling or augmentation.
        generator = torch.Generator().manual_seed(seed)
        if num_workers is None:  # 8 on a machine with many CPU threads (laptop: 22), 4 on Kaggle (4 threads)
            num_workers = min(8, max(4, (os.cpu_count() or 8) // 2))
        # train_batch_sampler (e.g. Dataset.ActorEmotionBatches) decides the batches itself instead of batch_size + shuffle.
        batching = (dict(batch_sampler=train_batch_sampler) if train_batch_sampler is not None else
                    dict(batch_size=self.batch_size, shuffle=True, generator=generator))
        if precompute_train:
            train_loader = DataLoader(self.precompute(train_dataset, n_freq_bins), pin_memory=True, **batching)
        else:
            train_loader = DataLoader(train_dataset, pin_memory=True,
                                      collate_fn=self.collate_fn(n_freq_bins, FeatureExtractor.numpy_collate), num_workers=num_workers,
                                      persistent_workers=num_workers > 0, **batching)
        val_loader = DataLoader(self.precompute(val_dataset, n_freq_bins), batch_size=self.batch_size, shuffle=False, pin_memory=True)
        test_loader = DataLoader(self.precompute(test_dataset, n_freq_bins), batch_size=self.batch_size, shuffle=False, pin_memory=True)

        spec, mfcc, wave, y, *_ = next(iter(train_loader))
        print("features precomputed" if precompute_train else "training features computed every epoch")
        print(f"Spectrogram: {spec.shape} (1 channel, float16; expanded to 3 channels before the model)")
        print(f"MFCC:        {mfcc.shape}")
        print(f"Waveform:    {wave.shape}")
        print(f"Labels:      {y.shape}")

        return train_loader, val_loader, test_loader
