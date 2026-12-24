import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    N,          # rows (reduction dim = dim 0)
    C,          # cols
    UNBIASED: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    c0 = pid * BLOCK_C
    cols = c0 + tl.arange(0, BLOCK_C)
    c_mask = cols < C

    rows = tl.arange(0, BLOCK_N)
    r_mask = rows < N

    # element (i, j) at i*C + j ; reduce over i for each column j
    acc_sum = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for _ in tl.range(0, tl.cdiv(N, BLOCK_N)):
        blk_mask = r_mask[:, None] & c_mask[None, :]
        xblk = tl.load(x_ptr + C * rows[:, None] + cols[None, :],
                       mask=blk_mask, other=0.0).to(tl.float32)
        acc_sum += tl.sum(xblk, 0)
        acc_sq += tl.sum(xblk * xblk, 0)

    denom = N - 1 if UNBIASED else N
    mean = acc_sum / N
    var = (acc_sq - N * mean * mean) / denom
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)

    for _ in tl.range(0, tl.cdiv(N, BLOCK_N)):
        blk_mask = r_mask[:, None] & c_mask[None, :]
        xb = tl.load(x_ptr + C * rows[:, None] + cols[None, :],
                     mask=blk_mask, other=0.0).to(tl.float32)
        res = xb / std[None, :]
        tl.store(out_ptr + C * rows[:, None] + cols[None, :],
                 res.to(x_ptr.dtype.element_ty), mask=blk_mask)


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
        BLOCK_C = 64
        BLOCK_N = min(_next_pow2(N), 128)
        grid = (triton.cdiv(C, BLOCK_C),)
        _std_div_kernel[grid](x, out, N, C, bool(self.unbiased),
                              BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
