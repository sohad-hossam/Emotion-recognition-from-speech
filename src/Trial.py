"""Run one experiment from a YAML settings file. From the project folder:

    python -m src.Trial configs/baseline.yaml
"""
# Must run before transformers is imported: loading wav2vec2 asynchronously crashes on Windows.
import os
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
# No "hub kernels": otherwise transformers asks the internet for replacement layers at every model.train() / eval()
# switch, and a dropped connection crashes the run (getaddrinfo failed).
os.environ["USE_HUB_KERNELS"] = "NO"

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.Dataset import (datasetSplitting, ActorEmotionBatches, EMOTION_TO_LABEL, speaker_from_file, WithActorIndex,
                         WithSpeaker)
from src.Models.BaseLineModel import BaselineModel
from src.PreProcessing.Augmentation import AugmentedDataset
from src.PreProcessing.FeatureExtraction import FeatureExtractor
from src.PreProcessing.ProcessingWaves import DATA_DIR, WavesPreProcessing
from src.PreProcessing.SpeakerStats import SpeakerStats
from src.Training import build_optimizer, set_seed, train

REQUIRED = {"seed", "batch_size", "model", "optimizer", "training", "split"}
OPTIONAL = {"augmentation", "speaker_norm"}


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

    speaker_stats = None
    if cfg.get("speaker_norm"):  # spectrogram and MFCC are normalised by each actor's own statistics
        if adversarial:
            raise ValueError("speaker_norm and speaker_adversarial cannot be used together")
        speaker_stats = SpeakerStats.load_or_compute(train_dataset.dataset, DATA_DIR / "speaker_stats.pt")
        train_dataset, val_dataset, test_dataset = (WithActorIndex(d, speaker_stats["actors"])
                                                    for d in (train_dataset, val_dataset, test_dataset))

    augmentation = cfg.get("augmentation")
    train_batch_sampler = None
    if cfg["model"].get("speaker_norm_fused"):  # the fused features minus each actor's average (see BaselineModel)
        if adversarial or speaker_stats is not None:
            raise ValueError("speaker_norm_fused cannot be combined with speaker_adversarial or speaker_norm")
        actors = sorted({speaker_from_file(f) for f in train_dataset.dataset.files})
        train_dataset, val_dataset, test_dataset = (WithActorIndex(d, actors)
                                                    for d in (train_dataset, val_dataset, test_dataset))
        # Balanced batches: 3 actors x 2 clips of each emotion; one pitch / speed change per actor and batch.
        train_batch_sampler = ActorEmotionBatches(train_dataset, seed=cfg["seed"] + int(resume),
                                                  shared_augmentation=bool(augmentation))

    if augmentation:  # training data only, new changes every epoch
        train_dataset = AugmentedDataset(train_dataset, every_epoch=True, **augmentation)

    feature_extractor = FeatureExtractor(batch_size=cfg["batch_size"], prosody=cfg["model"].get("use_prosody", False),
                                         speaker_stats=speaker_stats)
    model = BaselineModel(num_classes=len(EMOTION_TO_LABEL),
                          mfcc_time_steps=feature_extractor.mfcc_time_steps, **cfg["model"]).to(device)
    optimizer = build_optimizer(model, **cfg["optimizer"])
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # With augmentation, the training features must be computed again in every epoch.
    # When resuming, another seed avoids repeating the shuffling and augmentation of the first epochs.
    train_loader, val_loader, _ = feature_extractor.create_loaders(
        train_dataset, val_dataset, test_dataset, precompute_train=not augmentation, seed=cfg["seed"] + int(resume),
        train_batch_sampler=train_batch_sampler)

    # label_smoothing (not in the paper): the target is no longer 100% for the label, e.g. 0.1 -> about 92% for it and
    # the rest shared by the other 5 emotions, so clips whose label sounds wrong do not push the model too hard.
    training = dict(cfg["training"])
    criterion = nn.CrossEntropyLoss(label_smoothing=training.pop("label_smoothing", 0.0))
    train(model, train_loader, val_loader, optimizer, criterion, device,
          checkpoint_path=checkpoint_path, resume=resume, **training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one experiment from a YAML settings file.")
    parser.add_argument("config", help="for example configs/baseline.yaml")
    run_experiment(parser.parse_args().config)
