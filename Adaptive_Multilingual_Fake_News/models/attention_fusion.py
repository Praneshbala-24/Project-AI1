"""Module 5.14 - adaptive attention-based fusion with availability mask (Eqs. 3.7-3.9)."""
import torch
import torch.nn as nn


class MaskedAttentionFusion(nn.Module):
    def __init__(self, dims, d=64):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(k, d) for k in dims])          # h_ik = W_k f_ik + b_k
        self.Wa = nn.Linear(d, d)
        self.w = nn.Linear(d, 1, bias=False)

    def forward(self, feats, mask):
        """feats: list of K tensors (B, dim_k); mask: (B, K) with 1 = source available."""
        H = torch.stack([p(f) for p, f in zip(self.proj, feats)], dim=1)     # (B, K, d)
        e = self.w(torch.tanh(self.Wa(H))).squeeze(-1)                       # (B, K)
        e = e.masked_fill(mask == 0, float("-inf"))
        alpha = torch.softmax(e, dim=-1)                                     # masked softmax (3.8)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        return (alpha.unsqueeze(-1) * H).sum(1), alpha                       # z^(f) (3.9)
