import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_embed_kernel(
    x_ptr,
    W_ptr,
    b_ptr,
    out_ptr,
    N,          # number of selected rows (batch)
    E,          # embedding_dim
    D,          # classes (num_cols of W)
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    e0 = tl.arange(0, BLOCK_E)
    nn_idx = n0 + tl.arange(0, BLOCK_N)
    nn_mask = nn_idx < N
    # W is (E, D); selected column D_i gives row D_i of W = out[n, :]
    D_i = tl.load(x_ptr + nn_idx, mask=nn_mask, other=0)
    base = D_i[:, None] * E
    offs = base + e0[None, :]
    e_mask = (e0[None, :] < E)
    vals = tl.load(W_ptr + offs, mask=nn_mask[:, None] & e_mask)
    bias = tl.load(b_ptr + e0, mask=e0 < E, other=0.0)
    out = vals + bias[None, :]
    tl.store(out_ptr + nn_idx[:, None] * E + e0[None, :], out,
             mask=nn_mask[:, None] & e_mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())
        self.register_buffer("_ones", torch.ones(classes, dtype=torch.float32), persistent=False)

    def forward(self, x):
        W = self.seq[0].weight          # (E, C)
        b = self.seq[0].bias            # (E,)
        E = W.shape[0]
        C = W.shape[1]
        x = x.to(torch.int64).reshape(-1)
        N = x.numel()
        out = torch.empty((N, E), device=x.device, dtype=torch.float32)
        BLOCK_N = 1
        BLOCK_E = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _one_hot_embed_kernel[grid](
            x, W, b, out, N, E, C,
            BLOCK_N=BLOCK_N, BLOCK_E=BLOCK_E,
        )
        out = F.relu(out)
        return out.view(-1, E)
