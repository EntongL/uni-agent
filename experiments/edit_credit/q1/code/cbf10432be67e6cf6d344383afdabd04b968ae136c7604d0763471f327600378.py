import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(xp, yp, W: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    w = j % W
    r = pid * W + w
    mask = j < W
    x = tl.load(xp + r, mask=mask, other=float("-inf")).to(tl.float32)
    # tanh(x) = 1 - 2 / (1 + exp(2x))
    t = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * x))
    mx = tl.max(t, 0)
    e = tl.exp(t - mx)
    s = tl.sum(e, 0)
    tl.store(yp + r, e / s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, D, H, W = x.shape
        xp = x.npu().float()
        yp = torch.empty_like(xp)
        BLOCK = triton.next_power_of_2(W)
        grid = (B * D * H,)
        _tanh_softmax_kernel[grid](xp, yp, W=W, BLOCK=BLOCK)
        return yp
