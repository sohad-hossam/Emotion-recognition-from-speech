import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    """Paper section III.C.

    x = concat(spectrogram features, MFCC features)  -> audio properties
    g = wav2vec2 features (768-d)                     -> content

        x'   = LayerNorm(ReLU(FC512(x)))
        g'   = LayerNorm(ReLU(FC512(g)))
        h'   = LayerNorm(x' + g')
        a    = Sigmoid(FC768(h'))
        g''  = a * g            (element-wise)
        g''' = ReLU(FC256(g''))
    """

    def __init__(self, feature_dim=512, wave2Vec_dim=768, hidden_dim=512, out_dim=256):
        super().__init__()
        self.fc_features = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.fc_waveToVec = nn.Sequential(nn.Linear(wave2Vec_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.norm_h = nn.LayerNorm(hidden_dim)
        self.fc_activition = nn.Linear(hidden_dim, wave2Vec_dim)
        self.fc_out = nn.Sequential(nn.Linear(wave2Vec_dim, out_dim), nn.ReLU())

    def forward(self, features, waveToVec):
        all_features_conct = self.fc_features(features) + self.fc_waveToVec(waveToVec)
        output = self.norm_h(all_features_conct)
        fully_connected_out = self.fc_activition(output)
        activiation = torch.sigmoid(fully_connected_out)
        return self.fc_out(activiation * waveToVec)