import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.linear = nn.Linear(self.classes, self.embedding_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.reshape(-1)
        x = F.one_hot(x, num_classes=self.classes).float()
        return self.relu(self.linear(x))
