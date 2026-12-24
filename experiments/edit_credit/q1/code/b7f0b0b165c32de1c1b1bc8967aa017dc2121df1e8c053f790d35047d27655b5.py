import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _per_row_kernel(x1, x2, buf, M, N, BLOCK: tl.constexpr):
    # One row per program: 1D-tile vector over N, scalar row reduction.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    base = r * N
    a = tl.load(x1 + base + offs, mask=m, other=0.0)
    b = tl.load(x2 + base + offs, mask=m, other=0.0)
    tl.store(buf + base + offs, a * b, mask=m)
    tl.store(buf + N + base + offs, a * a, mask=m)
    tl.store(buf + 2 * N + base + offs, b * b, mask=m)


@triton.jit
def _reduce_kernel(buf, out, M, N, BLOCK: tl.constexpr):
    # 2D grid (M rows x 256 fixed programs); each program reduces one row.
    r = tl.program_id(0)
    row = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    if row == 0:
        b0 = r * N
    elif row == 1:
        b0 = N + r * N
    else:
        b0 = 2 * N + r * N
    acc = tl.zeros((BLOCK,), dtype=buf.dtype.element_ty)
    for i0 in tl.range(0, N, BLOCK * tl.num_programs(1)):
        idx = i0 + offs + tl.program_id(1) * BLOCK
        m = idx < N
        v = tl.load(buf + b0 + idx, mask=m, other=0.0)
        acc += tl.where(m, v, 0.0)
    tl.store(out + r * 3 + row, tl.sum(acc, 0))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = torch.flatten(x1, self.flatten_start_dim, self.flatten_end_dim)
        x2 = torch.flatten(x2, self.flatten_start_dim, self.flatten_end_dim)
        shape = x1.shape
        M = 1
        for s in shape[:-1]:
            M *= s
        N = shape[-1]
        dev = x1.device
        buf = torch.empty((3 * M * N,), dtype=x1.dtype, device=dev)
        _per_row_kernel[(M,)](x1, x2, buf, M, N, BLOCK=N)
        out = torch.empty((3 * M,), dtype=x1.dtype, device=dev)
        _reduce_kernel[(M, 256)](buf, out, M, N, BLOCK=128)
        dot = out.view(M, 3)[:, 0]
        n1 = torch.sqrt(out.view(M, 3)[:, 1])
        n2 = torch.sqrt(out.view(M, 3)[:, 2])
        sim = dot / (n1 * n2)
        return sim.reshape(shape[:-1])
