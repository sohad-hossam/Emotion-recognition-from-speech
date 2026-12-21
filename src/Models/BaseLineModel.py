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
from ..PreProcessing.Prosody import Prosody
from peft import LoraConfig, get_peft_model  # only needed for LoRA runs

## Full model

# All three branches must see **the same samples in the same order**, so one DataLoader produces all three inputs per batch:
# - spectrogram -> CNN
# - MFCC -> Bi-LSTM
# - raw waveform -> wav2vec2

# The CNN, the Bi-LSTM, the Attention Gate and the final FC are trained end-to-end with cross-entropy. wav2vec2 is pretrained and fine-tuned along with them.

class GradientReversal(torch.autograd.Function):
    """Speaker-adversarial training (Ganin & Lempitsky, 2015): does nothing going forward, but flips the
    gradient (times `scale`) going back. The speaker classifier after it learns to guess the actor, while
    everything before it is pushed to make that guess harder, i.e. to drop who is speaking."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


class BaselineModel(nn.Module):
    """Spectrogram->CNN, MFCC->Bi-LSTM, waveform->wav2vec2, fused by the Attention Gate.

    The final FC takes [CNN features, MFCC features, weighted wav2vec2 features],
    as in Figure 1 of the paper.
    """

    def __init__(self, num_classes=6, mfcc_time_steps=MFCC.MFCC_TIME_STEPS,
                 w2v_name="facebook/wav2vec2-base", dropout=0.1, attention_pooling=False, use_dropout=False,
                 use_alexnet=False, lora=None, cross_attention=False, aux_loss_weight=0.0, layer_mix=False,
                 cnn_norm=None, lstm_layer_norm=False, use_prosody=False, speaker_adversarial=None):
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
        # cnn_norm: normalisation in the CNN branch, "batch" or "group" (enhancement, see CNN.py)
        self.cnn = (AlexNet(out_dim=256, return_sequence=cross_attention) if use_alexnet else
                    CNN(out_dim=256, return_sequence=cross_attention, norm=cnn_norm))
        # use_prosody=True: the Bi-LSTM also gets 5 prosody values per frame (see Prosody); the FeatureExtractor
        # must be created with prosody=True too.
        lstm_inputs = MFCC.N_MFCC + (Prosody.N_FEATURES if use_prosody else 0)
        self.lstm = BiLSTM(input_size=lstm_inputs, time_steps=mfcc_time_steps, out_dim=256, lstm_dropout=0.5 if use_dropout else 0.0, attention_pooling=attention_pooling,
                           return_sequence=cross_attention, layer_norm=lstm_layer_norm)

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

        # Separate losses (not in the paper): during training, the CNN and the Bi-LSTM each also guess the emotion
        # with their own small classifier, so they must learn it themselves instead of leaving it to wav2vec2.
        # aux_loss_weight: how much these extra losses count next to the main one. 0 -> off.
        self.aux_loss_weight = aux_loss_weight
        if aux_loss_weight > 0:
            self.cnn_head = nn.Linear(256, num_classes)
            self.lstm_head = nn.Linear(256, num_classes)

        # layer_mix (not in the paper; as in the SUPERB benchmark): use a learned weighted average of all 13 wav2vec2
        # layers (its input + 12 transformer layers) instead of only the last one. False -> last layer only.
        self.layer_mix = layer_mix
        if layer_mix:
            n_layers = self.w2v.config.num_hidden_layers + 1            # 13 for wav2vec2-base
            self.layer_weights = nn.Parameter(torch.zeros(n_layers))    # all equal at the start

        # speaker_adversarial (not in the paper): settings such as {"num_speakers": 63, "weight": 0.3}. A small
        # classifier guesses the training actor from the fused features, behind a GradientReversal, so the features
        # learn to keep the emotion and drop the actor's identity. None -> off.
        # weight: strength of the reversal; train() raises it from 0 over the first epochs (adversary_scale).
        self.speaker_adversarial = speaker_adversarial
        self.adversary_scale = 0.0
        if speaker_adversarial is not None:
            self.speaker_head = nn.Sequential(nn.Linear(256 + 256 + 256, 256), nn.ReLU(),
                                              nn.Linear(256, speaker_adversarial["num_speakers"]))

    def forward(self, spectrogram, mfcc, wave, return_branches=False):
        """return_branches=True: also return the CNN's, the Bi-LSTM's and the speaker classifier's guesses
        (each None when it is off): (logits, cnn_logits, lstm_logits, speaker_logits)."""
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
        if self.layer_mix:
            layers = torch.stack(self.w2v(wave, output_hidden_states=True).hidden_states)  # [13, B, time, 768]
            weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)           # 13 weights that add up to 1
            w2v_seq = (weights * layers).sum(dim=0)                                         # [B, time, 768]
        else:
            w2v_seq = self.w2v(wave).last_hidden_state                                      # last layer only
        w2v_feat = w2v_seq.mean(dim=1)  # [B, 768]
        w2v_feat = self.w2v_dropout(w2v_feat)

        weighted_w2v = self.attGate(torch.cat([spec_feature, mfcc_feature], dim=1), w2v_feat)  # [B, 256]
        fused = torch.cat([spec_feature, mfcc_feature, weighted_w2v], dim=1)
        logits = self.classifier(self.classifier_dropout(fused))
        if return_branches:
            cnn_logits = self.cnn_head(spec_feature) if self.aux_loss_weight > 0 else None
            lstm_logits = self.lstm_head(mfcc_feature) if self.aux_loss_weight > 0 else None
            speaker_logits = (self.speaker_head(GradientReversal.apply(fused, self.adversary_scale))
                              if self.speaker_adversarial is not None else None)
            return logits, cnn_logits, lstm_logits, speaker_logits
        return logits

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
