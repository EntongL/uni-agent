import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_row_kernel(x1_ptr, x2_ptr, out_ptr,
                       K,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * K
    base2 = x2_ptr + row * K

    dot = tl.zeros((), dtype=tl.float32)
    na = tl.zeros((), dtype=tl.float32)
    nb = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        a = tl.load(base1 + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(base2 + offs, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)

    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        nd = x1.dim()
        sdim = self.flatten_start_dim
        edim = self.flatten_end_dim
        if sdim < 0:
            sdim = sdim + nd
        if edim < 0:
            edim = edim + nd
        # K = number of elements from dim sdim to edim inclusive
        K = 1
        for d in range(sdim, edim + 1):
            K = K * x1.shape[d]
        # leading flattened dim = product of dims before sdim
        M = 1
        for d in range(0, sdim):
            M = M * x1.shape[d]

        x1f = x1.view(M, K)
        x2f = x2.view(M, K)
        out = torch.empty((M,), dtype=torch.float32, device=x1.device)

        BLOCK_SIZE = 1024
        _cosine_row_kernel[(M,)](x1f, x2f, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
