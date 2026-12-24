import torch
import triton
import triton.language as tl


@triton.jit
def _div_rem_kernel(X, Y, denom_f, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < N
    x = tl.load(X + block, mask=mask)
    # torch.div(x, denominator) : float division by scalar denominator
    q = x / denom_f
    # torch.remainder(q, 2) : numpy-style remainder, sign follows divisor (2 > 0)
    # remainder(a, b) = a - b * floor(a / b)
    two = 2.0
    fl = tl.floor(q / two)
    rem = q - two * fl
    tl.store(Y + block, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        denom_f = float(self.denominator)
        BLOCK_SIZE = 128
        if N <= 0:
            return y
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_rem_kernel[grid](x, y, denom_f, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
