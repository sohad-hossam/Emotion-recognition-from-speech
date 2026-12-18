import librosa
import numpy as np
from torch.utils.data import DataLoader

class MFCC:
    # The paper reports 16 kHz audio and 40 HTK-style MFCC coefficients.
    SAMPLE_RATE = 16_000
    N_MFCC = 40
    MFCC_TIME_STEPS = 94

    def __init__(self, waveform):
        self.waveform = waveform

    @staticmethod
    def mfcc_collate(batch):
        # Each item is expected to be (waveform, label).
        waveforms, labels = zip(*batch)

        mfccs = []

        for waveform in waveforms:
            # Librosa expects a one-dimensional NumPy waveform.
            waveform = waveform.squeeze().detach().cpu().numpy()

            # Extract 40 MFCCs using the HTK Mel scale.
            # The paper does not specify the other MFCC extraction settings;
            # Librosa therefore uses its defaults for those.
            mfccs.append(librosa.feature.mfcc(
                y=waveform.astype(np.float32),
                sr=MFCC.SAMPLE_RATE,
                n_mfcc=MFCC.N_MFCC,
                htk=True,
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
