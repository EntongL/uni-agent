import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, d_ptr, out_ptr, n_elem, C, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    # row-major (B, C, H, W): channel = (offs // HW) // HW % C
    c = (offs // HW) // HW % C
    d = tl.load(d_ptr + c, mask=mask)
    y = s / d
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.input_shape = input_shape
        self.divisor_shape = divisor_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        B, C, H, W = self.input_shape
        HW = H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _sigmoid_div_kernel[grid](x, self.divisor, out, n_elem, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
