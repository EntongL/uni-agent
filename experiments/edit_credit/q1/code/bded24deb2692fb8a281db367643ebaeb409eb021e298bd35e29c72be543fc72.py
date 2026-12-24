import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(
    idx_ptr,
    W_ptr,      # (embedding_dim, classes) float32
    bias_ptr,   # (embedding_dim,) float32
    out_ptr,    # (B, embedding_dim) float32
    B,
    classes,
    embedding_dim,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total = B * embedding_dim
    mask = offs < total

    b = offs // embedding_dim
    k = offs % embedding_dim
    idx = tl.load(idx_ptr + b, mask=mask, other=0)

    w = tl.load(W_ptr + k * classes + idx, mask=mask, other=0.0)
    bias = tl.load(bias_ptr + k, mask=mask, other=0.0)
    acc = tl.maximum(w + bias, 0.0)  # ReLU

    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.long()
        B = x.shape[0]
        classes = self.classes
        embedding_dim = self.embedding_dim
        W = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((B, embedding_dim), device=x.device, dtype=torch.float32)

        BLK = 256
        total = B * embedding_dim
        grid = (triton.cdiv(total, BLK),)
        _one_hot_embed_kernel[grid](x, W, bias, out, B, classes, embedding_dim,
                                    BLK=BLK)
        return out
