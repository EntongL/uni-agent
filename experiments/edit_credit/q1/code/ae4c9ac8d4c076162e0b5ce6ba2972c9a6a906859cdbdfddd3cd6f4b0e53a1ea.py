import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_order_kernel(X, PART,
                       H, W, K,
                       BLOCK_W: tl.constexpr):
    # One program per (b, i): compute the K order statistics (descending) of the
    # last-dim row of length W, ignoring NaN. PART[b, i, j] = (j+1)-th largest.
    b = tl.program_id(0)
    i = tl.program_id(1)

    row_ptr = X + (b * H + i) * W
    offs = tl.arange(0, BLOCK_W)
    row = tl.load(row_ptr + offs, mask=offs < W, other=float("-inf"))
    row = tl.where(tl.isnan(row), float("-inf"), row)

    work = row
    for j in tl.static_range(K):
        m = tl.max(work, axis=0)
        idx = tl.argmax(work, axis=0)
        PART[(b * H + i) * K + j] = m
        work = tl.where(offs == idx, float("-inf"), work)


@triton.jit
def _sum_rows_kernel(PART, OUT,
                     H, K,
                     BLOCK_H: tl.constexpr):
    # OUT[b, j] = sum over i of PART[b, i, j], ignoring NaN.
    b = tl.program_id(0)
    j = tl.program_id(1)
    base = PART + (b * H) * K
    offs = tl.arange(0, BLOCK_H)
    vals = tl.load(base + offs * K + j, mask=offs < H, other=0.0)
    vals = tl.where(tl.isnan(vals), 0.0, vals)
    s = tl.sum(vals, axis=0)
    OUT[b * K + j] = s


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        K = self.k
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        part = torch.empty((B, H, K), dtype=x.dtype, device=x.device)

        BLOCK_W = triton.next_power_of_2(W)
        grid1 = (B, H)
        _topk_order_kernel[grid1](x, part, H, W, K, BLOCK_W=BLOCK_W)

        BLOCK_H = triton.next_power_of_2(H)
        grid2 = (B, K)
        _sum_rows_kernel[grid2](part, out, H, K, BLOCK_H=BLOCK_H)

        return out
