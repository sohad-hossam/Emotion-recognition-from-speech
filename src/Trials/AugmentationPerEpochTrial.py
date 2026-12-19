import numpy as np
import torch
import torch.nn as nn

from src.PreProcessing.ProcessingWaves import WavesPreProcessing
from src.Dataset import datasetSplitting, EMOTION_TO_LABEL
from src.PreProcessing.Augmentation import AugmentedDataset
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.Models.BaseLineModel import BaselineModel
from src.Training import build_optimizer, train, evaluate

import os
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"   # prevents the kernel crash

def AugmentationPerEpochTrial():
    """Train with random pitch, speed and noise changes, new ones every epoch."""
    run_trial(pitch_p=0.5, speed_p=0.5, noise_p=0.3, checkpoint_ending="_aug_epoch_lrdecay")


def PitchPerEpochTrial():
    """Train with pitch changes only, new ones every epoch."""
    run_trial(pitch_p=0.5, speed_p=0.0, noise_p=0.0, checkpoint_ending="_aug_pitch_epoch")


def SpeedPerEpochTrial():
    """Train with speed changes only, new ones every epoch."""
    run_trial(pitch_p=0.0, speed_p=0.5, noise_p=0.0, checkpoint_ending="_aug_speed_epoch")


def run_trial(pitch_p, speed_p, noise_p, checkpoint_ending):
    """The training steps shared by the three trials. pitch_p, speed_p, noise_p: chance of each change per clip."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    NUM_EPOCHS = 100
    W2V_LEARNING_RATE = 1e-5   # pretrained wav2vec2: small steps
    NEW_LEARNING_RATE = 1e-4   # CNN, Bi-LSTM, Attention Gate, classifier: trained from scratch
    BATCH_SIZE = 16
    NUM_WORKERS = 4            # processes that augment the clips; lower it if Windows runs out of memory (0 = slowest)
    N_FREQ_BINS = 200          # spectrogram frequency bins to keep, 20 Hz each (200 = 0-4 kHz, max 401 = 0-8 kHz)

    # Each setup gets its own file, so runs do not overwrite each other.
    CHECKPOINT_PATH = "baselineModel" + checkpoint_ending + ".pt"
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    waves = WavesPreProcessing()

    train_dataset, val_dataset, test_dataset = datasetSplitting()  # random split
    # No extra copy: each clip is changed (or left as it is) when it is read. Training data only.
    train_dataset = AugmentedDataset(train_dataset, every_epoch=True,
                                     pitch_p=pitch_p, speed_p=speed_p, noise_p=noise_p)
    print(f"Training with augmentation: {len(train_dataset)}")

    model = BaselineModel(num_classes=len(EMOTION_TO_LABEL)).to(device)
    optimizer = build_optimizer(model, w2v_lr=W2V_LEARNING_RATE, new_lr=NEW_LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
   
    # Validation and test features are computed once; training clips are processed again every epoch.
    feature_extractor = FeatureExtractor(batch_size=BATCH_SIZE)
    train_loader, val_loader, test_loader = feature_extractor.create_loaders(
        train_dataset, val_dataset, test_dataset, n_freq_bins=N_FREQ_BINS,
        precompute_train=False, num_workers=NUM_WORKERS
    )
    
    train(model, train_loader, val_loader, optimizer, criterion, device,
        num_epochs=NUM_EPOCHS, checkpoint_path=CHECKPOINT_PATH, lr_decay=True)
    
if __name__ == "__main__":
    AugmentationPerEpochTrial()