import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput


class Direction3DCNN(nn.Module):
    def __init__(self, input_dim=768, proj_dim=128, channels=128,
                 num_labels=4, dropout=0.4, num_heads=4):
        super().__init__()
        self.project = nn.Linear(input_dim, proj_dim)
        width = proj_dim + 3

        # depth1 (premise) -> depth2 (hypothesis) 的單向 attention
        self.attn = nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.compose = nn.Sequential(nn.Linear(proj_dim * 4, proj_dim), nn.GELU())
        self.norm = nn.LayerNorm(proj_dim)

        self.conv1 = nn.Conv3d(1, channels, (3, 3, width), padding=(1, 1, 0))
        self.conv2 = nn.Conv3d(channels, channels, (3, 3, 1), padding=(1, 1, 0))
        self.conv3 = nn.Conv3d(channels, channels, (3, 3, 1), padding=(1, 1, 0))

        self.fuse = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels + 4, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_labels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, matrix, mask, word_feats, sent_feats, labels=None):
        x = self.project(self.dropout(matrix))               # (B, 2, 15, proj)
        p, h = x[:, 0], x[:, 1]

        context, _ = self.attn(p, h, h, key_padding_mask=mask[:, 1] == 0,
                               need_weights=False)
        # p - context：premise 有、但 hypothesis 對不到的部分
        p = self.norm(p + self.compose(
            torch.cat([p, context, p - context, p * context], dim=-1)))

        x = torch.stack([p, h], dim=1)
        x = torch.cat([x, word_feats], dim=-1)               # (B, 2, 15, width)
        x = (x * mask.unsqueeze(-1)).unsqueeze(1)            # (B, 1, 2, 15, width)
        m = mask.unsqueeze(1)                                # (B, 1, 2, 15)

        x = F.gelu(self.conv1(x)).squeeze(-1) * m
        x = F.gelu(self.conv2(x.unsqueeze(-1))).squeeze(-1) * m
        x = F.gelu(self.conv3(x.unsqueeze(-1))).squeeze(-1)

        x = x.masked_fill(m == 0, -1e4).max(dim=-1).values   # (B, C, 2)
        z = F.gelu(x[:, :, 0] + self.fuse(x[:, :, 1]))
        logits = self.ffn(torch.cat([z, sent_feats], dim=-1))

        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)