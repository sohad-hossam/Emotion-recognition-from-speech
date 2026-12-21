"""Run one experiment from a YAML settings file. From the project folder:

    python -m src.Trial configs/baseline.yaml
"""
# Must run before transformers is imported: loading wav2vec2 asynchronously crashes on Windows.
import os
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.Dataset import datasetSplitting, EMOTION_TO_LABEL, WithSpeaker
from src.Models.BaseLineModel import BaselineModel
from src.PreProcessing.Augmentation import AugmentedDataset
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.PreProcessing.ProcessingWaves import WavesPreProcessing
from src.Training import build_optimizer, set_seed, train

REQUIRED = {"seed", "batch_size", "model", "optimizer", "training", "split"}
OPTIONAL = {"augmentation"}


def load_config(path):
    """Read the YAML file and stop early if a section is missing or misspelled."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing, unknown = REQUIRED - cfg.keys(), cfg.keys() - REQUIRED - OPTIONAL
    if missing or unknown:
        raise ValueError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    # YAML reads 1e-5 as text, so turn the optimizer values into numbers.
    cfg["optimizer"] = {name: float(value) for name, value in cfg["optimizer"].items()}
    return cfg


def run_experiment(config_path, resume=False, parentPath=""):
    """resume=True: continue from the saved checkpoint instead of starting from scratch."""
    cfg = load_config(config_path)
    checkpoint_path = parentPath + Path(config_path).stem + ".pt"  # configs/baseline.yaml -> baseline.pt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\nCheckpoint: {checkpoint_path}\nSettings: {cfg}")

    set_seed(cfg["seed"])  # before the model is created

    WavesPreProcessing()  # prepares the 3-second clips; skips the ones that already exist
    train_dataset, val_dataset, test_dataset = datasetSplitting(**cfg.get("split", {}))  # random split by default

    adversarial = cfg["model"].get("speaker_adversarial")
    if adversarial:  # training clips also carry the actor
        train_dataset = WithSpeaker(train_dataset)
        if len(train_dataset.speakers) != adversarial["num_speakers"]:
            raise ValueError(f"num_speakers is {adversarial['num_speakers']}, but training has {len(train_dataset.speakers)} actors")

    augmentation = cfg.get("augmentation")
    if augmentation:  # training data only, new changes every epoch
        train_dataset = AugmentedDataset(train_dataset, every_epoch=True, **augmentation)

    feature_extractor = FeatureExtractor(batch_size=cfg["batch_size"], prosody=cfg["model"].get("use_prosody", False))
    model = BaselineModel(num_classes=len(EMOTION_TO_LABEL),
                          mfcc_time_steps=feature_extractor.mfcc_time_steps, **cfg["model"]).to(device)
    optimizer = build_optimizer(model, **cfg["optimizer"])
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # With augmentation, the training features must be computed again in every epoch.
    # When resuming, another seed avoids repeating the shuffling and augmentation of the first epochs.
    train_loader, val_loader, _ = feature_extractor.create_loaders(
        train_dataset, val_dataset, test_dataset, precompute_train=not augmentation, seed=cfg["seed"] + int(resume))

    train(model, train_loader, val_loader, optimizer, nn.CrossEntropyLoss(), device,
          checkpoint_path=checkpoint_path, resume=resume, **cfg["training"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one experiment from a YAML settings file.")
    parser.add_argument("config", help="for example configs/baseline.yaml")
    run_experiment(parser.parse_args().config)
