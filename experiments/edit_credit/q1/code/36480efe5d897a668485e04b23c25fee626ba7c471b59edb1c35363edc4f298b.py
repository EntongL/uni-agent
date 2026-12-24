import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(
    idx_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, embed_dim,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    cols = tl.arange(0, 128)
    rmask = rows < batch_size
    idx = tl.load(idx_ptr + rows, mask=rmask, other=0)
    wbase = idx[:, None] * embed_dim
    obase = rows[:, None] * embed_dim
    for s in tl.range(0, embed_dim, 128):
        c = s + cols
        wrow = tl.load(w_ptr + wbase + c[None, :], mask=rmask[:, None], other=0.0)
        bias = tl.load(b_ptr + c)
        val = tl.maximum(wrow + bias[None, :], 0.0)
        tl.store(out_ptr + obase + c[None, :], val, mask=rmask[:, None])


def _linear_param(mod):
    return mod[0].weight if isinstance(mod, nn.Sequential) else mod.weight


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        device = x.device
        B = x.shape[0]
        C = self.classes
        E = self.embedding_dim
        W = _linear_param(self.linear).to(torch.float32)
        b = self.linear.bias.to(torch.float32)
        out = torch.empty((B, E), device=device, dtype=torch.float32)
        BR = 4
        grid = ((B + BR - 1) // BR,)
        _one_hot_embed_kernel[grid](x, W, b, out, B, E, BR=BR)
        return out
