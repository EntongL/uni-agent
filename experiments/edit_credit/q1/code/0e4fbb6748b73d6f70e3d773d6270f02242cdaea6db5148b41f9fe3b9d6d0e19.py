import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, alpha_ptr, out_ptr,
                       C, HW, N,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    xf = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # Numerically stable tanh: t = exp(-2|x|); tanh(x) = s * (1 - t) / (1 + t)
    ax = tl.abs(xf)
    t = tl.exp(-2.0 * ax)
    sgn = tl.where(xf < 0.0, -1.0, 1.0)
    y = sgn * (1.0 - t) / (1.0 + t)

    # Per-channel PReLU slope (NCHW layout: c = flat // HW)
    c = (offs // HW) % C
    a = tl.load(alpha_ptr + c, mask=mask, other=1.0)
    out = tl.where(y > 0.0, y, a * y)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        N = B * C * HW
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](
            x, self.prelu.weight.data, out,
            C, HW, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
