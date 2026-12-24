import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(idx_ptr, weight_ptr, out_ptr, B, D, BLOCK_SIZE: tl.constexpr):
    # out[b, :] = weight[idx[b], :]  (lookup via a pure index gather)
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK_SIZE)
    mask = i < D
    idv = tl.load(idx_ptr + b)
    vals = tl.load(weight_ptr + idv * D + i, mask=mask)
    tl.store(out_ptr + b * D + i, vals, mask=mask)


@triton.jit
def _mse_mean_kernel(emb_ptr, tgt_ptr, out_ptr, N, inv_n, BLOCK_SIZE: tl.constexpr):
    # Elementwise mean squared error: mean((emb - tgt)^2) over the B*D elements.
    nprog = tl.num_programs(0)
    total = 0.0
    for start in range(0, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        e = tl.load(emb_ptr + offs, mask=mask, other=0.0)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0)
        diff = e - t
        total += tl.sum(tl.where(mask, diff * diff, 0.0))
    tl.store(out_ptr, total * inv_n)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.D = embedding_dim
        table = torch.empty(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(table)
        elif weight_initializer == "normal":
            nn.init.normal_(table)
        self.table = nn.Parameter(table)

    def forward(self, x, target):
        B = x.shape[0]
        D = self.D
        N = B * D
        dev = x.device
        emb = torch.empty((B, D), device=dev, dtype=target.dtype)
        out = torch.empty(1, device=dev, dtype=target.dtype)
        _gather_kernel[(B,)](x, self.table, emb, B, D, BLOCK_SIZE=triton.next_power_of_2(D))
        _mse_mean_kernel[(1,)](emb, target, out, N, 1.0 / N, BLOCK_SIZE=128)
        return out
