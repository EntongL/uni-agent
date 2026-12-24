import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(
    X, Y, OUT,
    n_elements,
    HW,
    CW,
    DEGRAD,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # offs decompose into (n, c, hw): offs = n*CW + c*HW + hw
    n = offs // CW
    rem = offs % CW
    hw = rem % HW

    x_val = tl.load(X + offs, mask=mask)
    y_idx = n * HW + hw
    y_val = tl.load(Y + y_idx, mask=mask)

    res = x_val * y_val * DEGRAD
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        CW = C * HW
        n_elements = N * CW

        out = torch.empty_like(x)

        DEGRAD = 3.141592653589793 / 180.0
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mul_deg2rad_kernel[grid](
            x, y, out,
            n_elements, HW, CW, DEGRAD,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
