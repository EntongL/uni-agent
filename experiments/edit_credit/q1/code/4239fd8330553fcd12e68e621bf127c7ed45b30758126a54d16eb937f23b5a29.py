import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Y, dividend, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = tl.floor(x / dividend)
    r = x - q * dividend
    out = r >= divisor
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        N = x.numel()
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat, dtype=torch.bool)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](
            x_flat, y,
            float(self.dividend), float(self.divisor),
            N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.reshape(x.shape)
