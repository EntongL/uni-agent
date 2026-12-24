import os
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                          batch_size, embed_dim,
                          BR: tl.constexpr, BE: tl.constexpr, MODE: tl.constexpr):
    # out[i, j] = relu( X[idx-related] + b[j] ), one-hot row-dot-Linear.
    # MODE 0: W[idx[i], j]   MODE 1: W[j, idx[i]]
    pid = tl.program_id(0)
    i = pid * BR + tl.arange(0, BR)
    j = tl.arange(0, BE)
    rmask = i < batch_size
    cmask = j < embed_dim
    m = rmask[:, None] & cmask[None, :]
    idx = tl.load(idx_ptr + i, mask=rmask, other=0)
    if MODE == 0:
        wval = tl.load(w_ptr + idx[:, None] * embed_dim + j[None, :], mask=m, other=0.0)
    else:
        wval = tl.load(w_ptr + j[:, None] * batch_size + idx[None, :], mask=m, other=0.0)
    bias = tl.load(b_ptr + j, mask=cmask, other=0.0)
    out = tl.maximum(wval + bias[None, :], 0.0)
    tl.store(out_ptr + i[:, None] * embed_dim + j[None, :], out, mask=m)


def _linear_param(mod):
    return mod[0].weight if isinstance(mod, nn.Sequential) else mod.weight


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        device = x.device
        B = x.shape[0]
        C = self.seq[0].in_features
        E = self.seq[0].out_features
        W = _linear_param(self.seq).to(torch.float32)
        b = self.seq[0].bias.to(torch.float32)
        out = torch.empty((B, E), device=device, dtype=torch.float32)
        BR = 1
        BE = 128
        mode = int(os.environ.get("KMODE", "0"))
        _one_hot_embed_kernel[(B // BR,)](x, W, b, out, B, E, BR=BR, BE=BE, MODE=mode)
        return out
