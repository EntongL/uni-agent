import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_kernel(
    x_ptr, sum_ptr, sumsq_ptr,
    N, CHUNK,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    base = x_ptr + row * N
    start = chunk * CHUNK
    end = tl.minimum(start + CHUNK, N)
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for off in tl.range(start, end, BLOCK, loop_unroll_factor=1):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < end
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(x)
        ss += tl.sum(x * x)
    tl.atomic_add(sum_ptr + row, s)
    tl.atomic_add(sumsq_ptr + row, ss)


@triton.jit
def _apply_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr, sum_ptr, sumsq_ptr,
    N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * N
    total = tl.load(sum_ptr + row)
    sumsq = tl.load(sumsq_ptr + row)
    mean = total / N
    var = sumsq / N - mean * mean
    rstd = tl.rsqrt(var + eps)
    for off in tl.range(0, N, BLOCK, loop_unroll_factor=1):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        y = tl.minimum(tl.maximum(0.2 * y + 0.5, 0.0), 1.0)
        tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (list, tuple)):
            normalized_shape = tuple(normalized_shape)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = 1
        for s in self.normalized_shape:
            N *= s
        rows = x.numel() // N
        BLOCK = 4096
        CHUNK = 32768
        num_chunks = (N + CHUNK - 1) // CHUNK
        sums = torch.zeros(rows, dtype=torch.float32, device=x.device)
        sumsq = torch.zeros(rows, dtype=torch.float32, device=x.device)
        _reduce_kernel[(rows, num_chunks)](
            x, sums, sumsq, N, CHUNK, BLOCK=BLOCK,
        )
        _apply_kernel[(rows,)](
            x, self.weight, self.bias, out, sums, sumsq,
            N, self.eps, BLOCK=BLOCK,
        )
        return out
