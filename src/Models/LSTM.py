import numpy as np
import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    """MFCC encoder -> feature vector (paper section III.B.b).

    Paper: 2 Bi-LSTM layers with 256 hidden units; the outputs are flattened
    and passed through a fully connected layer + ReLU.
    The paper does not give that FC layer's size; 256 is an assumption.
    Dropout 0.5 between the LSTM layers follows the CA-MSER code (not in the paper).
    return_sequence=True: keep the time steps for cross-attention, [batch, time, out_dim].
    """

    def __init__(self, input_size=40, hidden_size=256, num_layers=2,
                 time_steps=301, out_dim=256, lstm_dropout=0.0, attention_pooling=False,
                 return_sequence=False, layer_norm=False):
        super().__init__()
        self.return_sequence = return_sequence
        self.attention_pooling = attention_pooling
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        if return_sequence:
            self.fc = nn.Linear(2 * hidden_size, out_dim)               # 512 → 256 for every time step
        elif attention_pooling:
            self.attention = nn.Sequential(
            nn.Linear(2 * hidden_size, 128),   # 512 → 128
            nn.Tanh(),
            nn.Linear(128, 1, bias=False),     # 128 → 1 score
        )
            self.fc = nn.Linear(2 * hidden_size, out_dim)               # 512 → 256
        else:
            self.fc = nn.Linear(time_steps * 2 * hidden_size, out_dim)  # your current line
    
        self.relu = nn.ReLU()
        self.gelu = nn.GELU()
        # Enhancement (not in the paper): LayerNorm before the final ReLU, so no output feature
        # stays 0 for every clip (dead ReLU). Off = nn.Identity (no weights), so old checkpoints still load.
        # Not used with return_sequence (cross-attention normalises the sequences itself).
        self.norm = nn.LayerNorm(out_dim) if layer_norm else nn.Identity()

    def forward(self, x):                      # x: [batch, time, n_mfcc]
        out, _ = self.lstm(x)                  # [batch, time, 2*hidden]
        if self.return_sequence:
            return self.gelu(self.fc(out))                # [batch, time, out_dim]
        if self.attention_pooling:
            scores = self.attention(out)       # [batch, time, 1]
            # Added silence (all MFCCs exactly 0) gets weight 0. A large negative number instead of -inf,
            # because a completely silent clip would otherwise give NaN.
            is_padding = (x == 0).all(dim=2, keepdim=True)
            weights = torch.softmax(scores.masked_fill(is_padding, -1e4), dim=1)  # sums to 1 over time
            out = (weights * out).sum(dim=1)   # [batch, 2*hidden]
        else:
            out = torch.flatten(out, start_dim=1)  # [batch, time*2*hidden]
        
        return self.relu(self.norm(self.fc(out)))  # [batch, out_dim]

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
