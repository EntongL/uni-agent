import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_log1p_kernel(X, Y, N, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # remainder(x, divisor) = x - floor(x / divisor) * divisor
    q = tl.floor(x / divisor)
    r = x - q * divisor
    # log1p(r) = log(r + 1)
    y = tl.log(r + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor, base):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_log1p_kernel[grid](x, y, N, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return y
