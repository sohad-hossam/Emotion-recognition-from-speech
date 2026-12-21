import random

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .Models.BaseLineModel import remove_speaker_mean
from .PreProcessing.FeatureExtraction import FeatureExtractor


def set_seed(seed=42):
    """Make the random choices repeatable. Call it before the model is created."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU and GPU

set_seed()

ADVERSARY_RAMP_EPOCHS = 5  # speaker-adversarial training: epochs until the gradient reversal reaches its full weight

def build_optimizer(model, w2v_lr=1e-5, alex_net_lr=None, new_lr=1e-4, weight_decay=0.01, layer_mix_lr=None):
    """AdamW with two learning rates: small for pretrained wav2vec2, larger for the new layers.

    The paper does not give the optimizer or learning rates; these are assumptions.
    AdamW with weight decay 0.01 follows the CA-MSER code (AdamW's default).
    layer_mix_lr: own learning rate (and no weight decay) for the 13 layer-mix weights. At new_lr they would barely
    move away from an equal average in one run. None -> they use new_lr like the other new layers.
    """
    # Freeze wav2vec2's first convolution layers. Its transformer layers are still trained.
    model.w2v.freeze_feature_encoder()

    # Split the trainable weights into two groups: wav2vec2, and everything else.
    w2v_ids = {id(p) for p in model.w2v.parameters()}
    w2v_params = [p for p in model.w2v.parameters() if p.requires_grad]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) not in w2v_ids]

    groups = [
        {"params": w2v_params, "lr": w2v_lr},
        {"params": new_params, "lr": new_lr},
    ]

    # If pretrained_lr is given, the pretrained AlexNet conv layers get that learning rate.
    if alex_net_lr is not None:
        pretrained_ids = {id(p) for p in model.cnn.alexnet.features.parameters()}
        groups[1]["params"] = [p for p in new_params if id(p) not in pretrained_ids]
        groups.append({"params": [p for p in new_params if id(p) in pretrained_ids], "lr": alex_net_lr})

    if layer_mix_lr is not None and model.layer_mix:
        groups[1]["params"] = [p for p in groups[1]["params"] if p is not model.layer_weights]
        groups.append({"params": [model.layer_weights], "lr": layer_mix_lr, "weight_decay": 0.0})

    # AdamW applies weight decay separately from the adaptive step (unlike Adam's weight_decay).
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def autocast(device, mixed_precision):
    """mixed_precision=True: the forward pass runs in bfloat16 where it is safe (about 1.5-2x faster on recent
    GPUs, no loss scaling needed). False: everything in float32, as before."""
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=mixed_precision)


def evaluate_speaker_norm(model, loader, criterion, device, mixed_precision=False):
    """Evaluation for speaker_norm_fused: first the fused features of ALL clips, then each actor's average over all
    of their clips is removed, then the classifier. Same return values as run_epoch."""
    model.eval()
    feats, labels, actors = [], [], []
    with torch.no_grad():
        for batch in loader:
            spec, mfcc, wave, y = FeatureExtractor.to_model_inputs(*batch[:4], device)
            with autocast(device, mixed_precision):
                feats.append(model.fuse(spec, mfcc, wave)[0].float())
            labels.append(y)
            actors.append(torch.as_tensor(batch[4]).to(device))
        y = torch.cat(labels)
        logits = model.classifier(remove_speaker_mean(torch.cat(feats), torch.cat(actors)))
        preds = logits.argmax(dim=1)
        return criterion(logits, y).item(), (preds == y).float().mean().item(), preds.cpu(), y.cpu()


def run_epoch(model, loader, criterion, device, optimizer=None, mixed_precision=False):
    """One pass over the loader. Trains when an optimizer is given, otherwise only evaluates.
    mixed_precision: see autocast."""
    train = optimizer is not None
    if model.speaker_norm_fused and not train:
        return evaluate_speaker_norm(model, loader, criterion, device, mixed_precision)
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    speaker_correct = 0
    all_preds, all_labels = [], []
    adversarial = model.speaker_adversarial is not None

    with torch.set_grad_enabled(train):
        for batch in loader:
            spec, mfcc, wave, y = FeatureExtractor.to_model_inputs(*batch[:4], device)
            # Actor of each clip: only with WithSpeaker (speaker_adversarial) or WithActorIndex (speaker_norm_fused)
            speaker = torch.as_tensor(batch[4]).to(device) if len(batch) > 4 else None
            if model.speaker_norm_fused and speaker is None:
                raise ValueError("speaker_norm_fused needs the actor of every clip (Dataset.WithActorIndex)")

            # Extra losses, in training only: the CNN's and the Bi-LSTM's own guesses (aux_loss_weight) and the
            # speaker classifier behind the gradient reversal (speaker_adversarial).
            extra_losses = train and (model.aux_loss_weight > 0 or adversarial)
            with autocast(device, mixed_precision):  # forward pass and losses; backward runs outside
                if extra_losses:
                    logits, cnn_logits, lstm_logits, speaker_logits = model(spec, mfcc, wave, return_branches=True,
                                                                            speaker=speaker)
                else:
                    logits = model(spec, mfcc, wave, speaker=speaker)
                loss = criterion(logits, y)  # main guess only, so the logged loss stays comparable with other runs

                if train:
                    total_loss_for_update = loss
                    if extra_losses and model.aux_loss_weight > 0:
                        total_loss_for_update = total_loss_for_update + model.aux_loss_weight * (
                            criterion(cnn_logits, y) + criterion(lstm_logits, y))
                    if adversarial:
                        # The reversal sits inside the model: this loss trains the speaker classifier to guess better,
                        # and pushes the features to make guessing harder.
                        total_loss_for_update = total_loss_for_update + criterion(speaker_logits, speaker)
                        speaker_correct += (speaker_logits.argmax(dim=1) == speaker).sum().item()
            if train:
                optimizer.zero_grad()
                total_loss_for_update.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * y.size(0)
            correct += (preds == y).sum().item()
            count += y.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

    if train:
        model.speaker_acc = speaker_correct / count  # how often the actor was guessed, for the log
    return total_loss / count, correct / count, torch.cat(all_preds), torch.cat(all_labels)


def train(model, train_loader, val_loader, optimizer, criterion, device,
          num_epochs=20, checkpoint_path="best_ser_model.pt", patience=4, lr_decay=False, resume=False,
          mixed_precision=False):
    """Train for num_epochs and keep the weights of the epoch with the best validation accuracy.

    patience: stop early after this many epochs in a row without a better
    validation accuracy. None -> always train for num_epochs.
    lr_decay: True -> halve the learning rates after 2 epochs in a row without a better validation loss.
    resume: True -> continue from the weights in checkpoint_path. Only the weights are saved there, so the
    optimizer, learning rates and epoch count start again.
    mixed_precision: True -> forward passes in bfloat16 (faster; see autocast). The weights stay float32.
    """
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1) if lr_decay else None
    best_val_acc = 0.0
    epochs_without_improvement = 0
    if resume:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        # Measure the loaded weights, so a worse epoch cannot overwrite them.
        val_loss, best_val_acc, _, _ = run_epoch(model, val_loader, criterion, device, mixed_precision=mixed_precision)
        if scheduler is not None:
            scheduler.step(val_loss)
        print(f"Resumed from {checkpoint_path} | val loss {val_loss:.4f} acc {best_val_acc:.4f}")
    for epoch in range(1, num_epochs + 1):
        if model.speaker_adversarial is not None:
            # Gradient reversal strength: 0 in epoch 1 (the speaker classifier first learns to guess),
            # then rising to the full weight by epoch ADVERSARY_RAMP_EPOCHS + 1, as in Ganin & Lempitsky's schedule.
            model.adversary_scale = model.speaker_adversarial["weight"] * min(1.0, (epoch - 1) / ADVERSARY_RAMP_EPOCHS)
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, mixed_precision)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device, mixed_precision=mixed_precision)

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")
        if model.speaker_adversarial is not None:
            print(f"  speaker guessed {model.speaker_acc:.4f} of the time (chance {1 / model.speaker_adversarial['num_speakers']:.4f}), "
                  f"reversal strength {model.adversary_scale:.2f}")

        if scheduler is not None:
            scheduler.step(val_loss)
            print(f"  learning rates: {[g['lr'] for g in optimizer.param_groups]}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> saved new best model (val acc {val_acc:.4f})")
        else:
            epochs_without_improvement += 1
            if patience is not None and epochs_without_improvement >= patience:
                print(f"Early stopping: no improvement for {patience} epochs")
                break

    return best_val_acc


def evaluate(model, loader, criterion, device, label_names, checkpoint_path):
    """Load the best checkpoint and report test metrics (run only once, after training)."""
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, test_preds, test_labels = run_epoch(model, loader, criterion, device)

    print(f"Test loss {test_loss:.4f} | Test accuracy {test_acc:.4f}\n")
    print(classification_report(test_labels, test_preds, target_names=label_names, digits=4))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(label_names)
    print(confusion_matrix(test_labels, test_preds))

    return test_acc
