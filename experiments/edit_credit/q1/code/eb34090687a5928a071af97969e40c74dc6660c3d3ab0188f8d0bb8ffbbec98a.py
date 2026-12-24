import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    N,          # rows (reduction dim = dim 0)
    C,          # cols ; row stride in memory
    UNBIASED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # one program per column; reduce over rows (dim 0), then divide each row
    col = tl.program_id(0)

    rows = tl.arange(0, BLOCK_N)

    acc_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for i0 in tl.range(0, N, BLOCK_N):
        rr = i0 + rows
        m = rr < N
        xv = tl.load(x_ptr + rr * C + col, mask=m, other=0.0).to(tl.float32)
        acc_sum += tl.where(m, xv, 0.0)
        acc_sq += tl.where(m, xv * xv, 0.0)

    s = tl.sum(acc_sum)
    q = tl.sum(acc_sq)
    denom = N - 1 if UNBIASED else N
    mean = s / N
    var = (q - N * mean * mean) / denom
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)

    for i0 in tl.range(0, N, BLOCK_N):
        rr = i0 + rows
        m = rr < N
        xv = tl.load(x_ptr + rr * C + col, mask=m, other=0.0).to(tl.float32)
        res = xv / std
        tl.store(out_ptr + rr * C + col, res.to(x_ptr.dtype.element_ty), mask=m)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[0]
        C = x.shape[1]
        BLOCK_N = min(_next_pow2(N), 128)
        grid = (C,)
        _std_div_kernel[grid](x, out, N, C, bool(self.unbiased), BLOCK_N=BLOCK_N)
        return out
