import torch
import torch.nn as nn
from transformers import Wav2Vec2Model
from .CNN import AlexNet

from .Attention import AttentionGate
from .CNN import CNN
from .CrossAttention import SymmetricCrossAttention
from ..PreProcessing.FeatureExtraction import FeatureExtractor
from .LSTM import BiLSTM
from ..PreProcessing.MFCC import MFCC
from peft import LoraConfig, get_peft_model  # only needed for LoRA runs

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
                 w2v_name="facebook/wav2vec2-base", dropout=0.1, attention_pooling=False, use_dropout=False,
                 use_alexnet=False, lora=None, cross_attention=False):
        super().__init__()
        if cross_attention and attention_pooling:
            raise ValueError("cross_attention replaces attention_pooling: turn one of them off")
        # Dropout 0.1 on each branch's features and before the classifier follows
        # the CA-MSER code (not in the paper). Off unless use_dropout=True.
        if not use_dropout:
            dropout = 0.0
        self.spec_dropout = nn.Dropout(dropout)
        self.mfcc_dropout = nn.Dropout(dropout)
        self.w2v_dropout = nn.Dropout(dropout)
        self.classifier_dropout = nn.Dropout(dropout)
        # use_alexnet=True: torchvision's AlexNet with ImageNet weights, as in the CA-MSER code.
        self.cnn = (AlexNet if use_alexnet else CNN)(out_dim=256, return_sequence=cross_attention)
        self.lstm = BiLSTM(input_size=MFCC.N_MFCC, time_steps=mfcc_time_steps, out_dim=256, lstm_dropout=0.5 if use_dropout else 0.0, attention_pooling=attention_pooling,
                           return_sequence=cross_attention)

        self.w2v = Wav2Vec2Model.from_pretrained(w2v_name)
        # lora: settings for peft's LoraConfig, such as {"r": 8, "lora_alpha": 16}. wav2vec2 is then frozen and only the
        # small LoRA matrices inside it are trained. None -> wav2vec2 itself is fine-tuned.
        if lora is not None:
            self.w2v = get_peft_model(self.w2v, LoraConfig(**lora))

        w2v_dim = self.w2v.config.hidden_size  # 768 for wav2vec2-base
        self.attGate = AttentionGate(feature_dim=256 + 256, wave2Vec_dim=w2v_dim, out_dim=256)
        self.classifier = nn.Linear(256 + 256 + 256, num_classes)
        # cross_attention=True: the CNN and Bi-LSTM features exchange information over time (not in the paper).
        self.cross_attention = SymmetricCrossAttention(dim=256, dropout=dropout) if cross_attention else None

    def forward(self, spectrogram, mfcc, wave):
        spec_feature, mfcc_feature = self.cnn(spectrogram), self.lstm(mfcc)
        if self.cross_attention is not None:  # time sequences -> one vector each
            # Added silence is exactly 0 in every frequency bin / MFCC.
            spec_padding = (spectrogram[:, 0] == 0).all(dim=1)    # [B, 301]
            mfcc_padding = (mfcc == 0).all(dim=2)                 # [B, 301]
            spec_feature, mfcc_feature = self.cross_attention(spec_feature, mfcc_feature, spec_padding, mfcc_padding)
        spec_feature = self.spec_dropout(spec_feature)            # [B, 256]
        mfcc_feature = self.mfcc_dropout(mfcc_feature)            # [B, 256]

        # The paper does not say how the wav2vec2 sequence becomes one vector;
        # averaging over time is an assumption.
        w2v_feat = self.w2v(wave).last_hidden_state.mean(dim=1)  # [B, 768]
        w2v_feat = self.w2v_dropout(w2v_feat)

        weighted_w2v = self.attGate(torch.cat([spec_feature, mfcc_feature], dim=1), w2v_feat)  # [B, 256]
        fused = torch.cat([spec_feature, mfcc_feature, weighted_w2v], dim=1)
        return self.classifier(self.classifier_dropout(fused))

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
