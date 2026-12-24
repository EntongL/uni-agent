import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_mse_kernel(idx_ptr, weight_ptr, tgt_ptr, out_ptr,
                    B, D, N, inv_n, BLOCK_SIZE: tl.constexpr):
    # Single launch: gather the row weight[idx[b]] per batch element and accumulate
    # the elementwise mean squared error against tgt over the B*D elements.
    nprog = tl.num_programs(0)
    total = 0.0
    for start in range(0, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        b = offs // D
        d = offs % D
        idv = tl.load(idx_ptr + b, mask=mask, other=0)
        e = tl.load(weight_ptr + idv * D + d, mask=mask, other=0.0)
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
        self.table = table

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        res.table = res.table.to(*args, **kwargs)
        return res

    def forward(self, x, target):
        B = x.shape[0]
        D = self.D
        N = B * D
        out = torch.empty(1, device=x.device, dtype=target.dtype)
        _emb_mse_kernel[(1,)](x, self.table, target, out, B, D, N, 1.0 / N,
                              BLOCK_SIZE=128)
        return out[0]
