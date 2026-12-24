import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    """Drop-in replacement for the reference Model.

    The reference flattens each input over dims [flatten_start_dim,
    flatten_end_dim] and then takes cosine_similarity over the default dim (1).
    After flatten(1, -1) the cosine dim is the last (vector) dimension, so each
    output element is the per-row cosine similarity of the two flattened rows.
    """

    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=flatten_start_dim, end_dim=flatten_end_dim)

    def forward(self, x1, x2):
        x1 = self.flatten(x1)
        x2 = self.flatten(x2)
        normed1 = F.normalize(x1, p=2, dim=1)
        normed2 = F.normalize(x2, p=2, dim=1)
        return torch.sum(normed1 * normed2, dim=1)
