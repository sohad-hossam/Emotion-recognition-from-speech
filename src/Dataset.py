from pathlib import Path

import soundfile as sf
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Sampler, Subset

from .PreProcessing.ProcessingWaves import PROCESSED_DIR

# Emotion code in the file name -> class index
EMOTION_TO_LABEL = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}


def label_from_file(audio_file):
    # File names look like 1001_DFA_ANG_XX.wav; the third part is the emotion.
    return EMOTION_TO_LABEL[audio_file.stem.split("_")[2]]


class CremaDataset(Dataset):
    def __init__(self, audio_dir):
        self.files = sorted(audio_dir.glob("*.wav"))

        if not self.files:
            raise ValueError(f"No WAV files found in {audio_dir}")

        print(f"Found {len(self.files)} WAV files")

        self.sample_rate = sf.info(self.files[0]).samplerate

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        current_audio_file = self.files[index]

        waveform, sample_rate = sf.read(
            current_audio_file,
            dtype="float32",
        )
        if waveform.ndim != 1:
            raise ValueError(
                f"Unexpected number of channels in {current_audio_file.name}"
            )

        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Unexpected sample rate in {current_audio_file.name}: {sample_rate}"
            )

        waveform = torch.from_numpy(waveform)

        return waveform, label_from_file(current_audio_file)


def speaker_from_file(audio_file):
    # The first part of the file name is the actor: 1001_DFA_ANG_XX.wav
    return audio_file.stem.split("_")[0]


class WithSpeaker(Dataset):
    """The clips of `subset` (from datasetSplitting), each as (waveform, label, speaker index).

    Speaker indices are 0..number of actors in the subset - 1. Needed for speaker-adversarial training.
    """

    def __init__(self, subset):
        self.subset = subset
        actors = [speaker_from_file(subset.dataset.files[i]) for i in subset.indices]
        self.speakers = sorted(set(actors))
        self.speaker_of = [self.speakers.index(a) for a in actors]

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        waveform, label = self.subset[index]
        return waveform, label, self.speaker_of[index]


class WithActorIndex(Dataset):
    """The clips of `subset`, each as (waveform, label, actor index), where the index is the actor's position in
    `actors` (all actors of the corpus). Needed for speaker normalisation, in every split.
    """

    def __init__(self, subset, actors):
        self.subset = subset
        position = {a: i for i, a in enumerate(actors)}
        self.actor_of = [position[speaker_from_file(subset.dataset.files[i])] for i in subset.indices]

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        waveform, label = self.subset[index]
        return waveform, label, self.actor_of[index]


class ActorEmotionBatches(Sampler):
    """Training batches for speaker_norm_fused: `actors` random actors x `per_emotion` clips of each of the 6 emotions
    (default 3 x 2 x 6 = 36 clips). Every actor's part of a batch has the same emotion mix, as all of an actor's clips
    have at test time, so the actor's batch average describes the voice, not an emotion.

    dataset: a WithActorIndex. shared_augmentation=True: yields (index, seed) pairs with one seed per actor in the
    batch, so AugmentedDataset gives all of that actor's clips the same pitch / speed change (one consistent voice).
    """

    def __init__(self, dataset, actors=3, per_emotion=2, seed=42, shared_augmentation=False):
        files, file_index = dataset.subset.dataset.files, dataset.subset.indices
        groups = {}
        for position, (i, actor) in enumerate(zip(file_index, dataset.actor_of)):
            groups.setdefault(actor, [[] for _ in EMOTION_TO_LABEL])[label_from_file(files[i])].append(position)
        self.groups = list(groups.values())  # [actor][emotion] -> positions in dataset
        self.actors, self.per_emotion = actors, per_emotion
        self.shared_augmentation = shared_augmentation
        self.batch_count = len(dataset) // (actors * per_emotion * len(EMOTION_TO_LABEL))  # about one epoch of clips
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.batch_count

    def __iter__(self):
        g = self.generator  # keeps its state, so every epoch gets new batches
        for _ in range(self.batch_count):
            batch = []
            for actor in torch.randperm(len(self.groups), generator=g)[:self.actors].tolist():
                voice_seed = torch.randint(2**62, (1,), generator=g).item()
                for clips in self.groups[actor]:
                    for k in torch.randperm(len(clips), generator=g)[:self.per_emotion].tolist():
                        batch.append((clips[k], voice_seed) if self.shared_augmentation else clips[k])
            yield batch


def datasetSplitting(processed_dir=PROCESSED_DIR, by_speaker=False):
    """Split into 70% train / 10% validation / 20% test.

    by_speaker=False: split the clips, so the same actor can appear in all three sets.
    by_speaker=True:  split the actors, so the test actors are never heard in training.
    """
    dataset = CremaDataset(processed_dir)
    indices = list(range(len(dataset)))

    if by_speaker:
        speakers = [speaker_from_file(f) for f in dataset.files]
        train_val_speakers, test_speakers = train_test_split(sorted(set(speakers)), test_size=0.2, random_state=42)
        train_speakers, val_speakers = train_test_split(train_val_speakers, test_size=0.125, random_state=42)
        print(f"Speakers: {len(train_speakers)} train, {len(test_speakers)} test, {len(val_speakers)} validation")

        train_idx_list = [i for i in indices if speakers[i] in train_speakers]
        val_idx_list = [i for i in indices if speakers[i] in val_speakers]
        test_idx_list = [i for i in indices if speakers[i] in test_speakers]
    else:
        # Labels come from the file names, so no audio has to be loaded here.
        labels = [label_from_file(f) for f in dataset.files]

        # Cut 1: 80% train+validation / 20% test
        train_val_idx_list, test_idx_list = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)
        # Cut 2: take 10% of all the data out of the 80% for validation
        train_val_labels = [labels[i] for i in train_val_idx_list]
        train_idx_list, val_idx_list = train_test_split(train_val_idx_list, test_size=0.125, stratify=train_val_labels, random_state=42)

    train_dataset = Subset(dataset, train_idx_list)
    validation_dataset = Subset(dataset, val_idx_list)
    test_dataset = Subset(dataset, test_idx_list)

    print(f"Training: {len(train_dataset)}")
    print(f"Test: {len(test_dataset)}")
    print(f"Validation: {len(validation_dataset)}")
    print(f"Sample rate: {dataset.sample_rate} Hz")
    print(f"Emotion labels: {EMOTION_TO_LABEL}")

    return train_dataset, validation_dataset, test_dataset
