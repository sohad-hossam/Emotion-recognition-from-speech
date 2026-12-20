import torch
from torch.utils.data import DataLoader  # Needed to create the data loaders


class Spectrogram:
    HOP_LENGTH = 160  # 10 ms at 16 kHz

    def __init__(self, waveform):
        self.waveform = waveform

    @staticmethod
    def waveform_to_log_spectrogram(waveform, n_freq_bins=200):
        # Paper reports 16 kHz audio.
        # This function assumes the waveform has already been resampled to 16 kHz.
        
        sample_rate = 16_000

        # 40 ms at 16,000 samples/second = 640 samples.
        win_length = 640

        # 10 ms at 16,000 samples/second = 160 samples.
        hop_length = Spectrogram.HOP_LENGTH

        # Paper reports a DFT length of 800.
        n_fft = 800

        # Paper specifies a Hamming window.
        # periodic=True is PyTorch's default-style window for STFT use;
        # the paper does not state whether the window is periodic or symmetric.
        window = torch.hamming_window(
            win_length,
            periodic=True,
            device=waveform.device,
            dtype=waveform.dtype,
        )

        # Compute the short-time Fourier transform.
        # With a real waveform, PyTorch returns the non-negative frequency bins.
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
        )

        # Convert complex values to power.
        # This is a practical choice, but the paper does not say whether it used power.
        power_spectrogram = stft.abs().pow(2)

        # Keep the first n_freq_bins of the 401 one-sided frequency bins (20 Hz each).
        # The default of 200 (0-4 kHz) is one interpretation of the paper's
        # phrase "the first 200 DFT points."
        spectrogram = power_spectrogram[:n_freq_bins, :]

        return torch.log(spectrogram + 1e-10)

    @staticmethod
    def spectrogram_collate(batch):
        # Each dataset item is expected to be a pair: (waveform, label).
        # Unzip a list of items into separate tuples of waveforms and labels.
        waveforms, labels = zip(*batch)

        # Convert each waveform independently into a spectrogram.
        specs = [Spectrogram.waveform_to_log_spectrogram(w) for w in waveforms]

        return specs, labels

    @staticmethod
    def test_create_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
        """Build train/validation/test loaders that turn waveforms into spectrograms."""
        # Training loader:
        # - shuffle=True: use a different sample order each epoch
        # - collate_fn: convert waveforms to spectrograms when forming each batch
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=Spectrogram.spectrogram_collate,
        )

        # Validation loader:
        # - shuffle=False: preserve order; shuffling is unnecessary for evaluation
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=Spectrogram.spectrogram_collate,
        )

        # Test loader: same evaluation settings as validation
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=Spectrogram.spectrogram_collate,
        )

        # Get one batch from the training loader to inspect its shapes
        x_spec, y = next(iter(train_loader))
        print(f"Spectrogram batch size: {len(x_spec)}")
        print(f"Spectrogram batch element shape: {x_spec[0].shape}")
        print(f"Labels batch : {y}")

        return train_loader, val_loader, test_loader
