import numpy as np
import torch
import torch.nn as nn

from src.PreProcessing.ProcessingWaves import WavesPreProcessing
from src.Dataset import datasetSplitting, EMOTION_TO_LABEL
from src.PreProcessing.Augmentation import add_augmented_copy
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.Models.BaseLineModel import BaselineModel
from src.Training import build_optimizer, train, evaluate


def AugmentationTrial():
    """Train with both pitch and speed changes."""
    run_trial(pitch=True, speed=True, checkpoint_ending="_aug")


def PitchTrial():
    """Train with pitch changes only."""
    run_trial(pitch=True, speed=False, checkpoint_ending="_aug_pitch")


def SpeedTrial():
    """Train with speed changes only."""
    run_trial(pitch=False, speed=True, checkpoint_ending="_aug_speed")


def run_trial(pitch, speed, checkpoint_ending):
    """The training steps shared by the three trials."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    NUM_EPOCHS = 10
    W2V_LEARNING_RATE = 1e-5   # pretrained wav2vec2: small steps
    NEW_LEARNING_RATE = 1e-4   # CNN, Bi-LSTM, Attention Gate, classifier: trained from scratch
    BATCH_SIZE = 16
    N_FREQ_BINS = 200          # spectrogram frequency bins to keep, 20 Hz each (200 = 0-4 kHz, max 401 = 0-8 kHz)

    SPLIT_BY_SPEAKER = False   # True: test actors are never heard in training (postponed for now)

    # Each setup gets its own file, so runs do not overwrite each other.
    CHECKPOINT_PATH = "baselineModel" + ("_speaker" if SPLIT_BY_SPEAKER else "") + checkpoint_ending + ".pt"
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    waves = WavesPreProcessing()

    train_dataset, val_dataset, test_dataset = datasetSplitting(by_speaker=SPLIT_BY_SPEAKER)
    train_dataset = add_augmented_copy(train_dataset, pitch=pitch, speed=speed)  # training data only
    print(f"Training with augmentation: {len(train_dataset)}")

    model = BaselineModel(num_classes=len(EMOTION_TO_LABEL)).to(device)
    optimizer = build_optimizer(model, w2v_lr=W2V_LEARNING_RATE, new_lr=NEW_LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
   
    # Spectrogram, MFCC and normalized waveform are computed once here (takes a few minutes).
    feature_extractor = FeatureExtractor(batch_size=BATCH_SIZE)
    train_loader, val_loader, test_loader = feature_extractor.create_loaders(
        train_dataset, val_dataset, test_dataset, n_freq_bins=N_FREQ_BINS
    )
    
    train(model, train_loader, val_loader, optimizer, criterion, device,
        num_epochs=NUM_EPOCHS, checkpoint_path=CHECKPOINT_PATH)