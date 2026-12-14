import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput


class Direction3DCNN(nn.Module):
    def __init__(self, input_dim = 768, proj_dim = 128, channels = 128,
                 num_labels = 4, dropout = 0.4):
        super().__init__()
        self.project = nn.Linear(input_dim, proj_dim)

        self.conv1 = nn.Conv3d(1, channels, (3, 3, proj_dim), padding = (1, 1, 0))
        self.conv2 = nn.Conv3d(channels, channels, (3, 3, 1), padding = (1, 1, 0))
        self.conv3 = nn.Conv3d(channels, channels, (3, 3, 1), padding = (1, 1, 0))

        self.fuse = nn.Linear(channels, channels)  
        self.ffn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_labels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, matrix, mask, labels = None):
        m = mask[:, None, :, :, None]
        x = self.project(self.dropout(matrix)).unsqueeze(1) * m

        m = mask[:, None, :, :]                  
        x = F.gelu(self.conv1(x)).squeeze(-1) * m   
        x = F.gelu(self.conv2(x.unsqueeze(-1))).squeeze(-1) * m
        x = F.gelu(self.conv3(x.unsqueeze(-1))).squeeze(-1)

        x = (x * m).sum(dim = -1) / m.sum(dim = -1).clamp(min = 1)   # (B, C, 2)
        premise, hypothesis = x[:, :, 0], x[:, :, 1]

        z = F.gelu(premise + self.fuse(hypothesis))
        logits = self.ffn(z)

        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)