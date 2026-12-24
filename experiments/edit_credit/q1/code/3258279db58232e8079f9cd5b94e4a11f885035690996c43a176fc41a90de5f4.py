import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    ptrs = X + row * N + offs_n
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    se = tl.exp(x - xmax)
    ssum = tl.sum(se, 0)
    logsum = xmax + tl.log(ssum)
    # ls_j = x_j - logsum (<= 0). Want P = prod_j ls_j over valid lanes.
    # P = (-1)^cnt * prod_j |ls_j| where cnt = #valid lanes with ls_j<0.
    # |ls_j| = logsum - x_j =: d >= 0. log|ls_j| = log(d). masked lanes -> 0 (identity).
    d = logsum - x  # valid: >=0 ; masked lane x=-inf -> d=+inf
    valid_pos = mask & (d > 0)
    logd = tl.where(valid_pos, tl.log(d), 0.0)
    sumlog = tl.sum(logd, 0)
    mag = tl.exp(sumlog)
    cnt = tl.sum(tl.where(valid_pos, 1, 0), 0)
    sign = tl.where((cnt % 2) == 0, 1.0, -1.0)
    # if any valid lane has ls_j == 0 (d==0), product is exactly 0
    has_zero = tl.sum(tl.where(mask & (d == 0), 1, 0), 0)
    res = tl.where(has_zero > 0, 0.0, sign * mag)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_prod_kernel[(batch,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
