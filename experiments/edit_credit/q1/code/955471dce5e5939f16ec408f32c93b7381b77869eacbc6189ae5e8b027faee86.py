import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, y_ptr, N, H, W, BLOCK_N: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hw_base = tl.program_id(2) * BLOCK_HW
    n_off = tl.arange(0, BLOCK_N)
    hw_off = tl.arange(0, BLOCK_HW)

    base = x_ptr + b * N * H * W + c * H * W
    x = tl.load(base + n_off[:, None] * (H * W) + hw_base + hw_off[None, :]).to(tl.float32)
    e2 = tl.exp(-2.0 * x)
    t = (1.0 - e2) / (1.0 + e2)
    m = tl.max(t, 0)
    e = tl.exp(t - m)
    s = tl.sum(e, 0)
    out = e / s
    y_base = y_ptr + b * N * H * W + c * H * W
    tl.store(y_base + n_off[:, None] * (H * W) + hw_base + hw_off[None, :], out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        y = torch.empty_like(x)
        HW = H * W
        BLOCK_N = 128
        BLOCK_HW = 64
        grid = (B, N, triton.cdiv(HW, BLOCK_HW))
        _tanh_softmax_kernel[grid](x, y, N, H, W, BLOCK_N=BLOCK_N, BLOCK_HW=BLOCK_HW)
        return y
