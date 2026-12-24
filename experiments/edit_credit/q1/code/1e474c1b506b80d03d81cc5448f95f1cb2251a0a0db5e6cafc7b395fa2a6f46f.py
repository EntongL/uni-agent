import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, HALF, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row: row = pid / W, w = pid % W
    row = pid // W
    w = pid % W
    c = row // (H * W)
    h = (row // W) % H
    # linear index of the start of this row's data
    base = (c * H + h) * W + w
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF
    x1 = tl.load(X + base * 2 * HALF + offs, mask=mask)
    x2 = tl.load(X + base * 2 * HALF + HALF + offs, mask=mask)
    r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
    r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
    out = r1 * r2
    # output row: same c, h, w; half width
    obase = (c * H + h) * W + w
    tl.store(Out + obase * HALF + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W, D = x.shape
        HALF = D // 2
        out = torch.empty((C, H, W, HALF), dtype=x.dtype, device=x.device)
        total_rows = C * H * W
        BLOCK = triton.next_power_of_2(HALF)
        _relu6_glu_kernel[(total_rows,)](x, out, HALF, C, H, W, BLOCK=BLOCK)
        return out
