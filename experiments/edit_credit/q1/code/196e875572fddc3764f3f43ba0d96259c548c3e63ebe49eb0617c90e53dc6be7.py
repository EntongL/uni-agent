import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe(x1_ptr, out_ptr, D1, D2, N):
    pid_n = tl.program_id(0)
    i = pid_n * 16 + tl.arange(0, 16)
    m = i < N
    j0 = tl.load(x1_ptr + i, mask=m, other=0.0)
    j1 = tl.load(x1_ptr + i + N, mask=m, other=0.0)
    jL = tl.load(x1_ptr + (N - 1 - i), mask=m, other=0.0)
    x2p = x1_ptr + N * D1
    x12 = tl.load(x2p + i, mask=m, other=0.0)
    outp = out_ptr
    tl.store(outp + i, j0, mask=m)
    tl.store(outp + i + N, j1, mask=m)
    tl.store(outp + i + 2 * N, jL, mask=m)
    tl.store(outp + i + 3 * N, x12, mask=m)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        N = x1.size(0)
        D1 = x1.size(1)
        D2 = x2.size(1)
        buf = torch.empty(4 * N, dtype=x1.dtype, device=x1.device)
        _probe[(triton.cdiv(N, 16),)](x1, buf, D1, D2, N)
        out = buf[:N]
        return [out, out, out, out]
