import librosa
import numpy as np
from torch.utils.data import DataLoader

class MFCC:
    # The paper reports 16 kHz audio and 40 HTK-style MFCC coefficients.
    SAMPLE_RATE = 16_000
    N_MFCC = 40
    NUM_SAMPLES = 48_000  # 3 s at 16 kHz

    # The paper does not specify the MFCC window or hop. Three options:
    # Librosa defaults (the original setting): 128 ms window, 32 ms hop -> 94 frames.
    LIBROSA_N_FFT = 2048
    LIBROSA_HOP_LENGTH = 512
    # CA-MSER repo: Librosa's default window, 10 ms hop -> 301 frames.
    REPO_N_FFT = 2048
    REPO_HOP_LENGTH = 160
    # Same as the paper's spectrogram: 40 ms window, 10 ms hop -> 301 frames.
    SPEC_N_FFT = 640
    SPEC_HOP_LENGTH = 160

    # Setting used by default.
    N_FFT = SPEC_N_FFT
    HOP_LENGTH = SPEC_HOP_LENGTH

    @staticmethod
    def time_steps(hop_length, num_samples=NUM_SAMPLES):
        # +1 frame because librosa pads both ends (center=True): 48,000 / 160 = 300 -> 301.
        return 1 + num_samples // hop_length

    MFCC_TIME_STEPS = 1 + NUM_SAMPLES // HOP_LENGTH  # 301 with the default setting

    def __init__(self, waveform):
        self.waveform = waveform

    @staticmethod
    def mfcc_collate(batch, n_fft=N_FFT, hop_length=HOP_LENGTH):
        # Each item is expected to be (waveform, label), optionally followed by the speaker.
        waveforms, labels, *_ = zip(*batch)

        mfccs = []

        for waveform in waveforms:
            # Librosa expects a one-dimensional NumPy waveform.
            waveform = waveform.squeeze().detach().cpu().numpy()

            # Extract 40 MFCCs using the HTK Mel scale.
            # Window and hop come from the arguments (see the LIBROSA_ / REPO_ / SPEC_ settings above).
            # All other settings are Librosa defaults.
            mfccs.append(librosa.feature.mfcc(
                y=waveform.astype(np.float32),
                sr=MFCC.SAMPLE_RATE,
                n_mfcc=MFCC.N_MFCC,
                htk=True,
                n_fft=n_fft,
                hop_length=hop_length,
            ))

        return mfccs, labels

    @staticmethod
    def test_create_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
        """Build train/validation/test loaders that turn waveforms into MFCCs."""
        # Training loader: shuffle=True -> a different sample order each epoch
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=MFCC.mfcc_collate,
        )

        # Validation loader: shuffle=False -> preserve order for evaluation
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=MFCC.mfcc_collate,
        )

        # Test loader: same evaluation settings as validation
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=MFCC.mfcc_collate,
        )

        # Get one batch from the training loader to inspect its shapes
        x_mfcc, y = next(iter(train_loader))
        print(f"MFCC batch size: {len(x_mfcc)}")
        print(f"MFCC batch: {x_mfcc[0]}")
        print(f"MFCC batch element shape: {x_mfcc[0].shape}")

        return train_loader, val_loader, test_loader
