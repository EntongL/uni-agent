import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, alpha_ptr, out_ptr,
                       B, C, HW,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * C * HW)

    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(2.0 * x)
    y = (e - 1.0) / (e + 1.0)
    idx_c = (offs // HW) % C
    a = tl.load(alpha_ptr + idx_c, mask=mask)
    out = tl.where(y > 0, y, a * y)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        N = B * C * HW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](
            x, self.prelu.weight.data, out,
            B, C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
