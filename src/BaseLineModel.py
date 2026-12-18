import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

from .Attention import AttentionGate
from .CNN import CNN
from .FeatureExtraction import FeatureExtractor
from .LSTM import BiLSTM
from .MFCC import MFCC

## Full model

# All three branches must see **the same samples in the same order**, so one DataLoader produces all three inputs per batch:
# - spectrogram -> CNN
# - MFCC -> Bi-LSTM
# - raw waveform -> wav2vec2

# The CNN, the Bi-LSTM, the Attention Gate and the final FC are trained end-to-end with cross-entropy. wav2vec2 is pretrained and fine-tuned along with them.

class BaselineModel(nn.Module):
    """Spectrogram->CNN, MFCC->Bi-LSTM, waveform->wav2vec2, fused by the Attention Gate.

    The final FC takes [CNN features, MFCC features, weighted wav2vec2 features],
    as in Figure 1 of the paper.
    """

    def __init__(self, num_classes=6, mfcc_time_steps=MFCC.MFCC_TIME_STEPS,
                 w2v_name="facebook/wav2vec2-base"):
        super().__init__()
        self.cnn = CNN(out_dim=256)
        self.lstm = BiLSTM(input_size=MFCC.N_MFCC, time_steps=mfcc_time_steps, out_dim=256)

        self.w2v = Wav2Vec2Model.from_pretrained(w2v_name)

        w2v_dim = self.w2v.config.hidden_size  # 768 for wav2vec2-base
        self.attGate = AttentionGate(feature_dim=256 + 256, wave2Vec_dim=w2v_dim, out_dim=256)
        self.classifier = nn.Linear(256 + 256 + 256, num_classes)

    def forward(self, spectrogram, mfcc, wave):
        spec_feature = self.cnn(spectrogram)     # [B, 256]
        mfcc_feature = self.lstm(mfcc)    # [B, 256]

        # The paper does not say how the wav2vec2 sequence becomes one vector;
        # averaging over time is an assumption.
        w2v_feat = self.w2v(wave).last_hidden_state.mean(dim=1)  # [B, 768]

        weighted_w2v = self.attGate(torch.cat([spec_feature, mfcc_feature], dim=1), w2v_feat)  # [B, 256]
        return self.classifier(torch.cat([spec_feature, mfcc_feature, weighted_w2v], dim=1))

    @classmethod
    def test_shapes(cls, loader, num_classes=6, n=2):
        """Shape check on one batch (untrained weights, on the CPU).

        loader: a loader from FeatureExtractor.create_loaders.
        """
        spec, mfcc, wave, _ = FeatureExtractor.to_model_inputs(*next(iter(loader)), "cpu")

        check_model = cls(num_classes=num_classes)
        check_model.eval()
        with torch.no_grad():
            logits = check_model(spec[:n], mfcc[:n], wave[:n])
        print(f"Logits shape: {logits.shape}")
