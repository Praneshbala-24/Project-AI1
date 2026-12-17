"""Module 5.15 - full model: encoder + evidence/credibility mappers + masked fusion + 3-class head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from .transformer_encoder import MultilingualEncoder
from .attention_fusion import MaskedAttentionFusion
from .evidence_model import EVID_DIM

CRED_DIM = 4


class FakeNewsVerifier(nn.Module):
    """Sources: 0 = semantic z^(s), 1 = evidence v, 2 = credibility u. Source masks let ablations
    (semantic-only, +evidence, full) share one code path."""
    def __init__(self, vocab_size, mode=C.ENCODER_MODE):
        super().__init__()
        self.encoder = MultilingualEncoder(vocab_size, mode)
        self.cred = nn.Linear(CRED_DIM, 16)                                   # u = ReLU(W_u s + b_u)  (3.6)
        self.fusion = MaskedAttentionFusion([self.encoder.out_dim, EVID_DIM, 16], C.FUSION_DIM)
        self.drop = nn.Dropout(C.DROPOUT)
        self.head = nn.Linear(C.FUSION_DIM, len(C.LABELS))                    # (3.10)

    def forward(self, ids, evid, cred, mask):
        z_s = self.encoder(ids)
        u = F.relu(self.cred(cred))
        z_f, alpha = self.fusion([z_s, evid, u], mask)
        return self.head(self.drop(z_f)), alpha
