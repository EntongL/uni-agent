import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_inplace_kernel(X, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(X + offs, tl.maximum(x, 0.0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.linear = nn.Linear(self.classes, self.embedding_dim)

    def forward(self, x):
        x = x.reshape(-1)
        onehot = F.one_hot(x, num_classes=self.classes).float()
        y = self.linear(onehot)
        y = y.contiguous()
        n = y.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _relu_inplace_kernel[grid](y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
