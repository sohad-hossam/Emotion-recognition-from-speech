# Must run before transformers is imported: loading wav2vec2 asynchronously crashes the kernel.
import os
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

import numpy as np
import torch
import torch.nn as nn

from src.Dataset import datasetSplitting, EMOTION_TO_LABEL
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.Models.BaseLineModel import BaselineModel
from src.Training import build_optimizer, train, evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

NUM_EPOCHS = 100
W2V_LEARNING_RATE = 1e-5   # pretrained wav2vec2: small steps
NEW_LEARNING_RATE = 1e-4   # CNN, Bi-LSTM, Attention Gate, classifier: trained from scratch
CHECKPOINT_PATH = "best_ser_model_attnpool_nodropout_seed42.pt"
BATCH_SIZE = 16

def AttentionPoolingNoDropOut():
    train_dataset, val_dataset, test_dataset = datasetSplitting()
    # Spectrogram, MFCC and normalized waveform are computed once here (takes a few minutes).
    feature_extractor = FeatureExtractor(batch_size=BATCH_SIZE)
    train_loader, val_loader, test_loader = feature_extractor.create_loaders(train_dataset, val_dataset, test_dataset)

    model = BaselineModel(num_classes=len(EMOTION_TO_LABEL),
                        mfcc_time_steps=feature_extractor.mfcc_time_steps,
                        attention_pooling=True,
                        use_dropout=False,
                        use_alexnet=False).to(device)
    optimizer = build_optimizer(model, w2v_lr=W2V_LEARNING_RATE, alex_net_lr=None, new_lr=NEW_LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    
    return model, train_loader, val_loader, optimizer, criterion

if __name__ == "__main__":
    model, train_loader, val_loader, optimizer, criterion = AttentionPoolingNoDropOut()
    train(model, train_loader, val_loader, optimizer, criterion, device, num_epochs=NUM_EPOCHS, checkpoint_path=CHECKPOINT_PATH, patience=4)
    