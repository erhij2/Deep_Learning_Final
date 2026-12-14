import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput


class Direction3DCNN(nn.Module):
    def __init__(self, input_dim=768, proj_dim=128, channels=128,
                 num_labels=4, dropout=0.4, max_words=15):
        super().__init__()
        self.project = nn.Linear(input_dim, proj_dim)
        width = proj_dim + 3
        self.interact = nn.Linear(max_words, width)          # 15 -> width

        self.conv1 = nn.Conv3d(1, channels, (3, 3, width), padding = (1, 1, 0))
        self.conv2 = nn.Conv3d(channels, channels, (3, 3, 1), padding = (1, 1, 0))
        self.conv3 = nn.Conv3d(channels, channels, (3, 3, 1), padding = (1, 1, 0))

        self.fuse = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels * 2 + 4, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_labels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, matrix, mask, word_feats, sent_feats, labels=None):
        # D1^T D2：(B, 15, 15)，先正規化成 cosine
        unit = F.normalize(matrix, dim=-1)
        sim = unit[:, 0] @ unit[:, 1].transpose(1, 2)
        sim = sim * mask[:, 0, :, None] * mask[:, 1, None, :]

        x = self.project(self.dropout(matrix))
        x = torch.cat([x, word_feats], dim=-1)               # (B, 2, 15, width)
        x = torch.cat([x, self.interact(sim).unsqueeze(1)], dim=1)   # (B, 3, 15, width)

        m = torch.cat([mask, mask[:, :1]], dim=1)            # 第三層的 row 是 premise 的詞
        x = (x * m.unsqueeze(-1)).unsqueeze(1)               # (B, 1, 3, 15, width)
        m = m.unsqueeze(1)                                   # (B, 1, 3, 15)

        x = F.gelu(self.conv1(x)).squeeze(-1) * m
        x = F.gelu(self.conv2(x.unsqueeze(-1))).squeeze(-1) * m
        x = F.gelu(self.conv3(x.unsqueeze(-1))).squeeze(-1)

        x = x.masked_fill(m == 0, -1e4).max(dim=-1).values   # (B, C, 3)
        z = F.gelu(x[:, :, 0] + self.fuse(x[:, :, 1]))
        logits = self.ffn(torch.cat([z, x[:, :, 2], sent_feats], dim=-1))

        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)