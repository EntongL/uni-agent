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
    BLK_B: tl.constexpr,
    BLK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_b = pid * BLK_B + tl.arange(0, BLK_B)
    offs_k = tl.arange(0, BLK_K)

    bmask = offs_b < B
    idx = tl.load(idx_ptr + offs_b, mask=bmask, other=0)

    # gather W[k][idx[b]] -> (BLK_B, BLK_K); W row stride = classes
    w = tl.load(W_ptr + offs_k[None, :] * classes + idx[:, None],
                mask=bmask[:, None], other=0.0)
    bias = tl.load(bias_ptr + offs_k)
    acc = w + bias[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    out = out_ptr + offs_b[:, None] * embedding_dim + offs_k[None, :]
    tl.store(out, acc, mask=bmask[:, None])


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

        BLK_K = triton.next_power_of_2(embedding_dim)
        BLK_B = 4
        grid = (triton.cdiv(B, BLK_B),)
        _one_hot_embed_kernel[grid](x, W, bias, out, B, classes, embedding_dim,
                                    BLK_B=BLK_B, BLK_K=BLK_K)
        return out
