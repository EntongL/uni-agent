import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(X, Out,
                      B, C, H, W,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * H * W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    for idx in range(pid, total, nprog):
        batch = idx // (C * H * W)
        rem = idx % (C * H * W)
        c = rem // (H * W)
        hw = rem % (H * W)

        base = X + ((batch * (2 * C) + c) * H + hw) * W
        a = tl.load(base + offs, mask=mask, other=0.0)
        bptr = base + (C * H * W) + offs
        b = tl.load(bptr, mask=mask, other=0.0)

        a = tl.log(a + 1.0)
        b = tl.log(b + 1.0)
        out = a * tl.sigmoid(b)

        obase = Out + ((batch * C + c) * H + hw) * W
        tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C2, H, W = x.shape
        C = C2 // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (256,)
        _log1p_glu_kernel[grid](x, out, B, C, H, W, BLOCK_SIZE=triton.next_power_of_2(W))
        return out
