import random

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .PreProcessing.FeatureExtraction import FeatureExtractor


def set_seed(seed=42):
    """Make the random choices repeatable. Call it before the model is created."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU and GPU

set_seed()

def build_optimizer(model, w2v_lr=1e-5, alex_net_lr=None, new_lr=1e-4, weight_decay=0.01):
    """AdamW with two learning rates: small for pretrained wav2vec2, larger for the new layers.

    The paper does not give the optimizer or learning rates; these are assumptions.
    AdamW with weight decay 0.01 follows the CA-MSER code (AdamW's default).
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

    # AdamW applies weight decay separately from the adaptive step (unlike Adam's weight_decay).
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the loader. Trains when an optimizer is given, otherwise only evaluates."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(train):
        for batch in loader:
            spec, mfcc, wave, y = FeatureExtractor.to_model_inputs(*batch, device)

            logits = model(spec, mfcc, wave)
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * y.size(0)
            correct += (preds == y).sum().item()
            count += y.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

    return total_loss / count, correct / count, torch.cat(all_preds), torch.cat(all_labels)


def train(model, train_loader, val_loader, optimizer, criterion, device,
          num_epochs=20, checkpoint_path="best_ser_model.pt", patience=4, lr_decay=False, resume=False):
    """Train for num_epochs and keep the weights of the epoch with the best validation accuracy.

    patience: stop early after this many epochs in a row without a better
    validation accuracy. None -> always train for num_epochs.
    lr_decay: True -> halve the learning rates after 2 epochs in a row without a better validation loss.
    resume: True -> continue from the weights in checkpoint_path. Only the weights are saved there, so the
    optimizer, learning rates and epoch count start again.
    """
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1) if lr_decay else None
    best_val_acc = 0.0
    epochs_without_improvement = 0
    if resume:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        # Measure the loaded weights, so a worse epoch cannot overwrite them.
        val_loss, best_val_acc, _, _ = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_loss)
        print(f"Resumed from {checkpoint_path} | val loss {val_loss:.4f} acc {best_val_acc:.4f}")
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")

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
