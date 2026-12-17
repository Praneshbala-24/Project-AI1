"""Module 5.7 / 5.8 - multilingual transformer encoder and article-level pooling (Eq. 3.1).

Two modes (config.ENCODER_MODE):
  compact    : transformers.XLMRobertaModel *architecture* (same layers/attention as XLM-R), small and
               randomly initialised, with a character-level Tamil+English vocabulary. Trains on CPU.
  pretrained : xlm-roberta-base weights + SentencePiece tokenizer (needs the HF hub; not run here).
"""
import unicodedata
import torch
import torch.nn as nn
from transformers import XLMRobertaConfig, XLMRobertaModel

import config as C

PAD, UNK, CLS, SEP = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<s>", "</s>"]


class CharTokenizer:
    """Character-level tokenizer over NFC text (Tamil vowel signs stay as separate code points)."""
    def __init__(self, vocab=None):
        self.vocab = vocab or {t: i for i, t in enumerate(SPECIALS)}

    def fit(self, texts, min_count=2):
        from collections import Counter
        cnt = Counter(ch for t in texts for ch in unicodedata.normalize("NFC", t))
        for ch, c in cnt.most_common():
            if c >= min_count and ch not in self.vocab:
                self.vocab[ch] = len(self.vocab)
        return self

    def encode(self, headline, body, max_len=C.MAX_LEN):
        h = unicodedata.normalize("NFC", headline); b = unicodedata.normalize("NFC", body)
        ids = [CLS] + [self.vocab.get(c, UNK) for c in h] + [SEP, SEP] + [self.vocab.get(c, UNK) for c in b] + [SEP]
        ids = ids[:max_len]
        return ids + [PAD] * (max_len - len(ids))

    def __len__(self):
        return len(self.vocab)


class MultilingualEncoder(nn.Module):
    """T_theta + Pool: tokens -> contextual states -> masked mean pooling -> z^(s)."""
    def __init__(self, vocab_size, mode=C.ENCODER_MODE):
        super().__init__()
        self.mode = mode
        if mode == "pretrained":
            self.backbone = XLMRobertaModel.from_pretrained(C.PRETRAINED_NAME)
            self.out_dim = self.backbone.config.hidden_size
        else:
            cfg = XLMRobertaConfig(vocab_size=vocab_size, hidden_size=C.D_MODEL, num_hidden_layers=C.N_LAYERS,
                                   num_attention_heads=C.N_HEADS, intermediate_size=C.FFN_DIM,
                                   max_position_embeddings=C.MAX_LEN + 4, pad_token_id=PAD, type_vocab_size=1,
                                   hidden_dropout_prob=C.DROPOUT, attention_probs_dropout_prob=C.DROPOUT)
            self.backbone = XLMRobertaModel(cfg, add_pooling_layer=False)
            self.out_dim = C.D_MODEL

    def forward(self, input_ids):
        attn = (input_ids != PAD).long()
        states = self.backbone(input_ids=input_ids, attention_mask=attn).last_hidden_state
        m = attn.unsqueeze(-1).float()
        return (states * m).sum(1) / m.sum(1).clamp(min=1.0)          # Pool(.)
