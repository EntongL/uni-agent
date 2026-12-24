import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         S, HW, BLOCK_S: tl.constexpr):
    # Input is contiguous [B, S, H, W]. F.softmax(x, dim=1) reduces over the
    # S (channel) axis, so for a fixed (b, h, w) we take softmax over the S
    # values whose addresses are stride S*HW apart.
    # pid0 = HW * B * HW programs; each owns one (b, hw) column.
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW
    base = b * (S * HW) + hw
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S
    x = tl.load(x_ptr + base + offs * HW, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    m = tl.max(y)
    e = tl.exp(y - m)
    s = tl.sum(e)
    res = e / s
    tl.store(out_ptr + base + offs * HW, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_S = max(1, triton.next_power_of_2(S))
        grid = (HW * B,)
        _tanh_softmax_kernel[grid](
            x, out, S, HW, BLOCK_S=BLOCK_S,
        )
        return out
