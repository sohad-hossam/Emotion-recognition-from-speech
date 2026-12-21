import torch.nn as nn
import torch.nn.functional as functional


class SymmetricCrossAttention(nn.Module):
    """Cross-attention in both directions between the CNN and Bi-LSTM sequences (not in the paper).

        spectrogram asks MFCC:  Q = spec, K = V = mfcc
        MFCC asks spectrogram:  Q = mfcc, K = V = spec

    Each result is added to its own input, normalized and averaged over time -> two [B, dim] vectors.
    """

    def __init__(self, dim=256, heads=4, dropout=0.0):
        super().__init__()
        self.spec_to_mfcc = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mfcc_to_spec = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_spec = nn.LayerNorm(dim)
        self.norm_mfcc = nn.LayerNorm(dim)

    @staticmethod
    def resize_padding(padding, time_steps):
        """Fit the padding mask [B, T] (True = added silence) to the length of a feature sequence."""
        # A step counts as speech if any of the original frames it covers is speech.
        speech = functional.adaptive_max_pool1d((~padding).float().unsqueeze(1), time_steps).squeeze(1) > 0
        # A completely silent clip would give NaN if everything were ignored, so nothing is ignored there.
        is_silence = ~speech                             # [B, time_steps], True = ignore this step
        has_speech = speech.any(dim=1, keepdim=True)     # [B, 1], False = the whole clip is silent        
        return is_silence & has_speech

    @staticmethod
    def mean_over_speech(x, mask):
        speech = (~mask).unsqueeze(2).to(x.dtype)        # [B, T, 1]
        return (x * speech).sum(dim=1) / speech.sum(dim=1)  # [B, dim]

    def forward(self, spec, mfcc, spec_padding, mfcc_padding):
        """spec: [B, T1, dim], mfcc: [B, T2, dim]. The two lengths may differ."""
        spec_mask = self.resize_padding(spec_padding, spec.size(1))
        mfcc_mask = self.resize_padding(mfcc_padding, mfcc.size(1))

        spec_new, _ = self.spec_to_mfcc(spec, mfcc, mfcc, key_padding_mask=mfcc_mask, need_weights=False)
        mfcc_new, _ = self.mfcc_to_spec(mfcc, spec, spec, key_padding_mask=spec_mask, need_weights=False)

        spec = self.norm_spec(spec + spec_new)
        mfcc = self.norm_mfcc(mfcc + mfcc_new)
        return self.mean_over_speech(spec, spec_mask), self.mean_over_speech(mfcc, mfcc_mask)
