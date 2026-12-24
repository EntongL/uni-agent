import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                          batch_size, C, E,
                          BR: tl.constexpr, BE: tl.constexpr):
    # out[i, j] = relu( one_hot(x[i]) @ W^T + b )[i, j]
    #           = relu( W[j, x[i]] + b[j] )
    # W is nn.Linear weight, shape (E, C) -> W[out, in].  idx has shape (B,).
    # Tile is [BR, BE]: row i (batch), col j (embed dim).
    # flat index of W[j, x[i]] in (E, C) layout = j*C + x[i].
    pid_i = tl.program_id(0)
    pid_e = tl.program_id(1)
    i = pid_i * BR + tl.arange(0, BR)
    j = pid_e * BE + tl.arange(0, BE)
    rmask = i < batch_size
    cmask = j < E
    m = rmask[:, None] & cmask[None, :]
    idx = tl.load(idx_ptr + i, mask=rmask, other=0)
    wval = tl.load(w_ptr + j[None, :] * C + idx[:, None], mask=m, other=0.0)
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
