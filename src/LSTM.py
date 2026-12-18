import numpy as np
import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    """MFCC encoder -> feature vector (paper section III.B.b).

    Paper: 2 Bi-LSTM layers with 256 hidden units; the outputs are flattened
    and passed through a fully connected layer + ReLU.
    The paper does not give that FC layer's size; 256 is an assumption.
    """

    def __init__(self, input_size=40, hidden_size=256, num_layers=2,
                 time_steps=94, out_dim=256):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(time_steps * 2 * hidden_size, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):                      # x: [batch, time, n_mfcc]
        out, _ = self.lstm(x)                  # [batch, time, 2*hidden]
        out = torch.flatten(out, start_dim=1)  # [batch, time*2*hidden]
        return self.relu(self.fc(out))         # [batch, out_dim]

    @classmethod
    def test_shapes(cls, mfcc_loader, input_size=40, time_steps=94):
        """Shape check only (untrained weights). Training happens inside BaselineModel.

        mfcc_loader: a loader from MFCC.test_create_loaders.
        """
        x_mfcc, _ = next(iter(mfcc_loader))
        x_lstm = torch.from_numpy(np.stack(x_mfcc)).float().transpose(1, 2).contiguous()   # [batch, time, MFCC]

        lstm_model = cls(input_size=input_size, time_steps=time_steps)
        with torch.no_grad():
            lstm_features = lstm_model(x_lstm)
        print(f"LSTM input shape [batch, time, MFCC]: {x_lstm.shape}")
        print(f"LSTM feature shape: {lstm_features.shape}")
