import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows_per = M * N // tl.num_programs(0)
    row_start = pid * rows_per
    row_end = tl.minimum(row_start + rows_per, M * N)
    for base in range(row_start, row_end, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < row_end
        row = offs // N
        col = offs % N
        vals = tl.load(X + row * 3 * N + col, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)  # relu
        # gelu: x * 0.5 * (1 + erf(x / sqrt(2)))
        gelu = vals * 0.5 * (1.0 + tl.erf(vals * 0.7071067811865475))
        out_row = row // 3
        out_col = col
        # write relu(x); max over the 3 channels is handled below
        tl.store(Out + out_row * N + out_col, gelu, mask=mask)


@triton.jit
def _relu_gelu_max_kernel_full(X, Out, N, BLOCK: tl.constexpr):
    # Each program handles one output row (one of M rows), reading 3 input rows.
    pid = tl.program_id(0)
    row_off = pid * tl.num_programs(0)
    for r in range(row_off, tl.num_programs(0) * tl.num_programs(0), tl.num_programs(0)):
        pass
    # simple: one program per output row
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(X + pid * N + cols, mask=mask, other=0.0)
    b = tl.load(X + (pid + 1) * N + cols, mask=mask, other=0.0)
    c = tl.load(X + (pid + 2) * N + cols, mask=mask, other=0.0)
    a = tl.maximum(a, 0.0)
    b = tl.maximum(b, 0.0)
    c = tl.maximum(c, 0.0)
    ga = a * 0.5 * (1.0 + tl.erf(a * 0.7071067811865475))
    gb = b * 0.5 * (1.0 + tl.erf(b * 0.7071067811865475))
    gc = c * 0.5 * (1.0 + tl.erf(c * 0.7071067811865475))
    m = tl.maximum(tl.maximum(ga, gb), gc)
    tl.store(Out + pid * N + cols, m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        M = shape[0] * shape[2]  # 16 * 64
        N = shape[3]  # 128
        out = torch.empty((shape[0], 1, shape[2], shape[3]), device=x.device, dtype=x.dtype)
        x_flat = x.reshape(-1, N)
        out_flat = out.reshape(-1, N)
        BLOCK = max(N, 128)
        _relu_gelu_max_kernel_full[(M,)](x_flat, out_flat, N, BLOCK=BLOCK)
        return out
