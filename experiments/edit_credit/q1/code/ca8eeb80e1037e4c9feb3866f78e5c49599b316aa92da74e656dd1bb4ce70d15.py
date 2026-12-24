import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, div_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # sigmoid
    sig = tl.sigmoid(x)
    # divisor has shape (1, 64, 1, 1) over (batch, C, H, W); element index maps to channel
    C = 64
    # last two dims are H*W
    HW = 32 * 32
    flat = offs  # linear index
    c = (flat // HW) % C
    d = tl.load(div_ptr + c, mask=mask)
    out = sig / d
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_div_kernel[grid](x, self.divisor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
