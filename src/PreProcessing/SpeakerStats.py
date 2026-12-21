from functools import partial

import torch
from torch.utils.data import DataLoader

from .FeatureExtraction import FeatureExtractor, speech_length
from .MFCC import MFCC
from .Spectrogram import Spectrogram


class SpeakerStats:
    """Speaker normalisation (enhancement, not in the paper): every actor's own mean and standard deviation of each
    spectrogram bin and each MFCC coefficient, so that a clip can be normalised by its actor's voice.

    The statistics are measured once on the clips of every actor (no labels are used), on features that are
    already standardised per clip, and saved to a file. Test actors are included: their (unlabelled) audio is
    used for their own statistics, as speaker normalisation needs some audio of the speaker.
    Only the spectrogram and the MFCCs are normalised; the raw waveform given to wav2vec2 is left as it is.
    """

    @staticmethod
    def _collate(batch, n_freq_bins):
        waveforms, _ = zip(*batch)
        spec, mfcc, *_ = FeatureExtractor.final_collate(batch, n_freq_bins=n_freq_bins)
        lengths = [speech_length(w) for w in waveforms]
        spec_frames = torch.tensor([1 + n // Spectrogram.HOP_LENGTH for n in lengths])
        mfcc_frames = torch.tensor([MFCC.time_steps(MFCC.HOP_LENGTH, n) for n in lengths])
        return spec[:, 0], mfcc.transpose(1, 2), spec_frames, mfcc_frames  # [B,200,T], [B,40,T]

    @staticmethod
    def compute(dataset, actors, actor_of_file, n_freq_bins=200):
        """dataset: a CremaDataset (all clips, in order). actor_of_file: actor index of each file."""
        n_actors = len(actors)
        sums = {k: [torch.zeros(n_actors, d, dtype=torch.float64) for _ in range(2)]
                for k, d in (("spec", n_freq_bins), ("mfcc", MFCC.N_MFCC))}
        counts = {"spec": torch.zeros(n_actors, dtype=torch.float64), "mfcc": torch.zeros(n_actors, dtype=torch.float64)}

        loader = DataLoader(dataset, batch_size=64, shuffle=False,
                            collate_fn=partial(SpeakerStats._collate, n_freq_bins=n_freq_bins))
        position = 0
        for spec, mfcc, spec_frames, mfcc_frames in loader:
            actors_in_batch = torch.tensor(actor_of_file[position:position + len(spec)])
            position += len(spec)
            for name, x, frames in (("spec", spec, spec_frames), ("mfcc", mfcc, mfcc_frames)):
                mask = (torch.arange(x.size(2)).unsqueeze(0) < frames.unsqueeze(1)).unsqueeze(1)  # [B,1,T], speech frames
                x = (x * mask).double()
                sums[name][0].index_add_(0, actors_in_batch, x.sum(dim=2))
                sums[name][1].index_add_(0, actors_in_batch, (x ** 2).sum(dim=2))
                counts[name].index_add_(0, actors_in_batch, mask.sum(dim=(1, 2)).double())
            print(f"Speaker statistics: {position}/{len(dataset)} clips", end="\r")
        print()

        stats = {"actors": actors, "n_files": len(dataset)}
        for name in ("spec", "mfcc"):
            mean = sums[name][0] / counts[name].unsqueeze(1)
            var = sums[name][1] / counts[name].unsqueeze(1) - mean ** 2
            stats[name + "_mean"] = mean.float()
            stats[name + "_std"] = var.clamp(min=0).sqrt().float()
        return stats

    @staticmethod
    def load_or_compute(dataset, cache_path):
        """dataset: the CremaDataset. Returns the statistics, computed once and saved at cache_path."""
        from ..Dataset import speaker_from_file
        names = [speaker_from_file(f) for f in dataset.files]
        actors = sorted(set(names))
        if cache_path.exists():
            stats = torch.load(cache_path)
            if stats["n_files"] == len(dataset) and stats["actors"] == actors:
                print(f"Speaker statistics loaded from {cache_path}")
                return stats
        print(f"Computing speaker statistics for {len(actors)} actors")
        stats = SpeakerStats.compute(dataset, actors, [actors.index(n) for n in names])
        torch.save(stats, cache_path)
        return stats
