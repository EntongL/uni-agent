import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=flatten_start_dim, end_dim=flatten_end_dim)

    def forward(self, x1, x2):
        x1 = self.flatten(x1)
        x2 = self.flatten(x2)
        return F.cosine_similarity(x1, x2)
