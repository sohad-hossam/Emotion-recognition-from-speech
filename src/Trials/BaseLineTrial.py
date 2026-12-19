import numpy as np
import torch
import torch.nn as nn

from src.PreProcessing.ProcessingWaves import WavesPreProcessing
from src.Dataset import datasetSplitting, EMOTION_TO_LABEL
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.Models.BaseLineModel import BaselineModel
from src.Training import build_optimizer, train, evaluate

# No Augmentation
# trying MFCC changes in the parameters
# Epoch 03 | train loss 0.5886 acc 0.7867 | val loss 0.8204 acc 0.7154
#  -> saved new best model (val acc 0.7154)

#Evulation --> 70.5
def run_trial():
    """The training steps shared by the three trials."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    NUM_EPOCHS = 8
    W2V_LEARNING_RATE = 1e-5   # pretrained wav2vec2: small steps
    NEW_LEARNING_RATE = 1e-4   # CNN, Bi-LSTM, Attention Gate, classifier: trained from scratch
    BATCH_SIZE = 16
    N_FREQ_BINS = 200          # spectrogram frequency bins to keep, 20 Hz each (200 = 0-4 kHz, max 401 = 0-8 kHz)

    SPLIT_BY_SPEAKER = False   # True: test actors are never heard in training (postponed for now)

    # Each setup gets its own file, so runs do not overwrite each other.
    CHECKPOINT_PATH = "baselineModel_MFCC_changes.pt"
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    waves = WavesPreProcessing()

    train_dataset, val_dataset, test_dataset = datasetSplitting(by_speaker=SPLIT_BY_SPEAKER)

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

    evaluate(model, test_loader, criterion, device, list(EMOTION_TO_LABEL.keys()), CHECKPOINT_PATH)