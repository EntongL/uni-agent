import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(
    X, B, OUT,
    M, N,
    BLK_N: tl.constexpr,
):
    row = tl.program_id(0)
    c_offs = tl.arange(0, BLK_N)
    b = tl.load(B + c_offs)
    # iterate over feature columns in tiles of BLK_N
    base_x = X + row * N
    base_o = OUT + row * N
    for cb in tl.range(0, tl.cdiv(N, BLK_N)):
        cols = cb * BLK_N + c_offs
        mask = cols < N
        xv = tl.load(base_x + cols, mask=mask)
        yv = tl.maximum(xv + b, 0.0)
        tl.store(base_o + cols, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLK_N = triton.next_power_of_2(N)
        out = torch.empty_like(x)
        # one program per row
        grid = (M,)
        _bias_relu_kernel[grid](x, self.bias, out, M, N, BLK_N=BLK_N)
        return out
