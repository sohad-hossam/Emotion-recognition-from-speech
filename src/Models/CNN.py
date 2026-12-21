import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights


class CNN(nn.Module):
    """Spectrogram encoder -> 256-d feature vector (paper section III.B.a).

    return_sequence=True: keep the time steps for cross-attention, [B, 37, 256], without the final FC.
    norm: None (paper), "batch" (BatchNorm) or "group" (GroupNorm + LayerNorm, per clip).
    """

    def __init__(self, out_dim=256, return_sequence=False, norm=None):
        super().__init__()
        self.return_sequence = return_sequence

        # The paper describes these five convolution layers and filter counts.
        # Padding="same" is an implementation choice; the paper doesn't specify padding.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=11, padding="same")
        self.conv2 = nn.Conv2d(64, 192, kernel_size=5, padding="same")
        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, padding="same")
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, padding="same")
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding="same")
        self.relu = nn.ReLU()

        # Enhancement (not in the paper): normalisation after each conv and before the final ReLU.
        # Without it, about 2/3 of the 256 output features end up always 0 (dead ReLUs).
        # "batch": averages over the batch; in evaluation it uses averages stored from the (augmented)
        #          training clips, which held val accuracy back on clean clips.
        # "group": every clip is normalised by itself, the same in training and evaluation.
        # Off = nn.Identity (does nothing, has no weights), so old checkpoints still load.
        if norm == "batch":
            norm2d, norm_fc = nn.BatchNorm2d, nn.BatchNorm1d
        elif norm == "group":
            norm2d, norm_fc = (lambda channels: nn.GroupNorm(32, channels)), nn.LayerNorm
        elif norm is None:
            norm2d, norm_fc = (lambda channels: nn.Identity()), (lambda size: nn.Identity())
        else:
            raise ValueError(f'norm must be None, "batch" or "group", not {norm!r}')
        # The names stay bn1... for every kind, so models saved with BatchNorm still load.
        self.bn1, self.bn2, self.bn3 = norm2d(64), norm2d(192), norm2d(384)
        self.bn4, self.bn5 = norm2d(256), norm2d(256)
        self.bn_fc = norm_fc(out_dim)

        # The paper mentions max pooling, but does not specify its exact
        # size or where it is applied. These placements are assumptions.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Assumption (not in the paper): squeeze the feature map to 6x6 before
        # flattening. Without it, fc1 would take 256*37*25 = 236,800 inputs
        # (~60M parameters), which is far too slow to train on a CPU.
        self.adaptive_pool = nn.AdaptiveAvgPool2d((6, 6))

        # Fully connected layer with 256 neurons + ReLU, as in the paper.
        if not return_sequence:
            self.fc1 = nn.Linear(256 * 6 * 6, out_dim)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool(self.relu(self.bn5(self.conv5(x))))  # [B, 256, freq, time]
        if self.return_sequence:
            return x.mean(dim=2).transpose(1, 2)  # average over frequency -> [B, time, 256]
        x = self.adaptive_pool(x)
        x = torch.flatten(x, start_dim=1)
        return self.relu(self.bn_fc(self.fc1(x)))

    @classmethod
    def test_shapes(cls, spec_loader, n=4):
        """Shape check only (untrained weights). Training happens inside BaselineModel.

        spec_loader: a loader from Spectrogram.test_create_loaders.
        """
        x_spec, _ = next(iter(spec_loader))
        x_cnn = torch.stack(x_spec[:n]).unsqueeze(1).repeat(1, 3, 1, 1)   # [n, 3, 200, 301]

        cnn_layer = cls()
        with torch.no_grad():
            cnn_features = cnn_layer(x_cnn)
        print(f"CNN input shape: {x_cnn.shape}")
        print(f"CNN feature shape: {cnn_features.shape}")
        print(f"CNN parameters: {sum(p.numel() for p in cnn_layer.parameters()):,}")
        
class AlexNet(nn.Module):
    def __init__(self, out_dim=256, return_sequence=False):
        super().__init__()
        self.return_sequence = return_sequence
        # torchvision's AlexNet with ImageNet weights
        self.alexnet = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
        # Replace its classifier (4096 → 4096 → 1000 ImageNet classes)
        # with the paper's FC 256 + ReLU
        # (not needed when the time steps are kept for cross-attention).
        self.alexnet.classifier = (nn.Identity() if return_sequence else
                                   nn.Sequential(nn.Linear(256 * 6 * 6, out_dim), nn.ReLU()))

    def forward(self, x):          # x: [B, 3, 200, 301]
        if self.return_sequence:
            return self.alexnet.features(x).mean(dim=2).transpose(1, 2)  # [B, time, 256]
        return self.alexnet(x)     # [B, 256]