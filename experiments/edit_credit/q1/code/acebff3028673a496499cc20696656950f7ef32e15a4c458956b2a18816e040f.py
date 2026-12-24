import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                          batch_size, C, E,
                          BR: tl.constexpr, BE: tl.constexpr):
    # out[i, j] = relu( one_hot(x[i]) @ W^T + b )[i, j]
    #           = relu( W[x[i], j] + b[j] )
    # W has shape (E, C) (Linear weight, row j, col class).  idx has shape (B,).
    # Result tile is [BR, BE]: row i (batch), col j (embed dim).
    pid_i = tl.program_id(0)
    pid_e = tl.program_id(1)
    i = pid_i * BR + tl.arange(0, BR)
    j = pid_e * BE + tl.arange(0, BE)
    rmask = i < batch_size
    cmask = j < E
    m = rmask[:, None] & cmask[None, :]
    idx = tl.load(idx_ptr + i, mask=rmask, other=0)
    # gather row x[i] of W for each i (row), each output channel j (col): [BR, BE]
    wval = tl.load(w_ptr + idx[:, None] * C + j[None, :], mask=m, other=0.0)
    bias = tl.load(b_ptr + j, mask=cmask, other=0.0)
    out = tl.maximum(wval + bias[None, :], 0.0)
    tl.store(out_ptr + i[:, None] * E + j[None, :], out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        device = x.device
        lin = self.seq[0]
        B = x.shape[0]
        C = lin.in_features
        E = lin.out_features
        W = lin.weight.to(torch.float32)
        b = lin.bias.to(torch.float32)
        idx = x.reshape(-1).to(torch.int64)
        out = torch.empty((B, E), device=device, dtype=torch.float32)
        BE = 64
        BR = 8
        grid = ((B + BR - 1) // BR, (E + BE - 1) // BE)
        _one_hot_embed_kernel[grid](idx, W, b, out, B, C, E, BR=BR, BE=BE)
        return out
