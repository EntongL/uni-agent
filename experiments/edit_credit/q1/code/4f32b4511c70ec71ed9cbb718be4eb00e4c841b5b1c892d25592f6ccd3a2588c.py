import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Y, S, R,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * S
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    x = tl.load(X + base + offs, mask=mask)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    if S < R:
        sign = tl.where(offs < S, sign, 0.0)
    tl.store(Y + base + offs, sign, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        R = x.shape[-1]
        S = x.shape[-2]
        if R <= S:
            S = R
        BLOCK_SIZE = 128
        if R > BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(R)
        grid = (x.numel() // R,)
        _tril_sign_kernel[grid](x, out, S, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
