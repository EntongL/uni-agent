import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dot_rows_kernel(x1_ptr, x2_ptr, dot_ptr,
                     N, H, W, C,
                     ROWS, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    r = tl.program_id(1)
    r0 = r * ROWS
    for rr in tl.range(ROWS):
        row = r0 + rr
        base = (i * N + row * H * W).to(tl.int64)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < (H * W)
        a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.sum(a * b, axis=0)
        tl.store(dot_ptr + (i * N + row), d)


@triton.jit
def _norm_rows_kernel(x1_ptr, x2_ptr, na_ptr, nb_ptr,
                      N, H, W, C,
                      ROWS, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    r = tl.program_id(1)
    r0 = r * ROWS
    for rr in tl.range(ROWS):
        row = r0 + rr
        base = (i * N + row * H * W).to(tl.int64)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < (H * W)
        a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        na = tl.sum(a * a, axis=0)
        nb = tl.sum(b * b, axis=0)
        tl.store(na_ptr + (i * N + row), na)
        tl.store(nb_ptr + (i * N + row), nb)


@triton.jit
def _per_i_reduce_kernel(dot_ptr, na_ptr, nb_ptr, out_ptr,
                         N, C, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = (i * N + offs).to(tl.int64)
    ab = tl.load(dot_ptr + base, mask=mask, other=0.0)
    a2 = tl.load(na_ptr + base, mask=mask, other=0.0)
    b2 = tl.load(nb_ptr + base, mask=mask, other=0.0)
    sim = tl.sum(ab, axis=0) / tl.sqrt(tl.sum(a2, axis=0) * tl.sum(b2, axis=0))
    tl.store(out_ptr + i, sim)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        N, C, H, W = x1.shape
        HW = H * W
        device = x1.device
        out = torch.empty(C, dtype=torch.float32, device=device)
        dot = torch.empty(N * C, dtype=torch.float32, device=device)
        na = torch.empty(N * C, dtype=torch.float32, device=device)
        nb = torch.empty(N * C, dtype=torch.float32, device=device)
        BHW = triton.next_power_of_2(max(HW, 1))
        ROWS = 8
        _dot_rows_kernel[(C, N // ROWS)](x1, x2, dot, N, H, W, C, ROWS,
                                         BLOCK_SIZE=BHW)
        _norm_rows_kernel[(C, N // ROWS)](x1, x2, na, nb, N, H, W, C, ROWS,
                                          BLOCK_SIZE=BHW)
        BN = triton.next_power_of_2(max(N, 1))
        _per_i_reduce_kernel[(C,)](dot, na, nb, out, N, C, BLOCK_SIZE=BN)
        return out
