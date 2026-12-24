import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, N, power, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # map flat offset -> (row, col) of the square matrix
    row = offs // N
    col = offs % N
    # torch.triu keeps the upper triangle (col >= row); the lower triangle is 0.
    triu_mask = col >= row

    val = tl.where(triu_mask, x, 0.0)

    # torch.pow(val, power). power is a positive integer (2). This Triton build
    # has no tl.pow, and the log/exp path produced NaN on the zeroed entries,
    # so compute the integer power by exact repeated multiplication (0 ** k == 0).
    y = val
    for _ in range(power - 1):
        y = y * val

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = int(power)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _triu_pow_kernel[grid](x, out, N, self.power, BLOCK=BLOCK)
        return out
