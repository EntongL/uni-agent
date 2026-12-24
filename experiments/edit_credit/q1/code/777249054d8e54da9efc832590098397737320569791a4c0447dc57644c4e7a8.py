import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(
    idx_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, classes, embed_dim,
    BL: tl.constexpr, BE: tl.constexpr,
):
    pid = tl.program_id(0)
    i = tl.arange(0, BL)
    j = tl.arange(0, BE)
    m = (i[:, None] < batch_size) & (j[None, :] < embed_dim)
    idx = tl.load(idx_ptr + i, mask=i < batch_size, other=0)
    # out[i, j] = w[idx[i], j] + b[j]   (one-hot row dot W row idx = W row idx)
    wrow = tl.load(w_ptr + idx[:, None] * embed_dim + j[None, :], mask=m, other=0.0)
    bias = tl.load(b_ptr + j, mask=j < embed_dim, other=0.0)
    out = tl.maximum(wrow + bias[None, :], 0.0)
    tl.store(out_ptr + i[:, None] * embed_dim + j[None, :], out, mask=m)


def _linear_param(mod):
    # robust to self.seq being a Sequential or a Linear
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
        BL = max(triton.next_power_of_2(B), 1)
        BE = max(triton.next_power_of_2(E), 1)
        _one_hot_embed_kernel[(B,)](x, W, b, out, B, C, E, BL=BL, BE=BE)
        return out
