import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, OUT, S0, S1, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    row = tl.load(X + b * S0 + i * BLOCK + tl.arange(0, BLOCK))
    mask = tl.arange(0, BLOCK) <= i
    sgn = tl.where(row > 0, 1.0, tl.where(row < 0, -1.0, 0.0))
    out = tl.where(mask, sgn, 0.0)
    tl.store(OUT + b * S0 + i * BLOCK + tl.arange(0, BLOCK), out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        b, r, c = x.shape
        BLOCK = triton.next_power_of_2(c)
        _tril_sign_kernel[(b, r)](x, out, r * c, c, BLOCK=BLOCK)
        return out
