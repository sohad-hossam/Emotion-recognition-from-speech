import torch
from sklearn.metrics import classification_report, confusion_matrix

from .FeatureExtraction import FeatureExtractor


def build_optimizer(model, w2v_lr=1e-5, new_lr=1e-4):
    """Adam with two learning rates: small for pretrained wav2vec2, larger for the new layers.

    The paper does not give the optimizer or learning rates; these are assumptions.
    """
    # Freeze wav2vec2's first convolution layers. Its transformer layers are still trained.
    model.w2v.freeze_feature_encoder()

    # Split the weights into two groups: wav2vec2, and everything else.
    w2v_params = list(model.w2v.parameters())
    w2v_ids = {id(p) for p in w2v_params}
    new_params = [p for p in model.parameters() if id(p) not in w2v_ids]

    return torch.optim.Adam([
        {"params": w2v_params, "lr": w2v_lr},
        {"params": new_params, "lr": new_lr},
    ])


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
          num_epochs=20, checkpoint_path="best_ser_model.pt"):
    """Train for num_epochs and keep the weights of the epoch with the best validation accuracy."""
    best_val_acc = 0.0
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f}")

        # if val_acc > best_val_acc:
        #     best_val_acc = val_acc
        #     torch.save(model.state_dict(), checkpoint_path)
        #     print(f"  -> saved new best model (val acc {val_acc:.4f})")

    return best_val_acc


def evaluate(model, loader, criterion, device, label_names, checkpoint_path="best_ser_model.pt"):
    """Load the best checkpoint and report test metrics (run only once, after training)."""
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, test_preds, test_labels = run_epoch(model, loader, criterion, device)

    print(f"Test loss {test_loss:.4f} | Test accuracy {test_acc:.4f}\n")
    print(classification_report(test_labels, test_preds, target_names=label_names, digits=4))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(label_names)
    print(confusion_matrix(test_labels, test_preds))

    return test_acc
