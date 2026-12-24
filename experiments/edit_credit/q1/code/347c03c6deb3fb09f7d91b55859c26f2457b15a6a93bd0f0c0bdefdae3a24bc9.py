import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(x_ptr, out_ptr, N, log2_exp, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    xp = tl.exp2(x * log2_exp)  # x ** exponent
    m = tl.max(xp, axis=0)
    v = tl.exp(xp - m)
    v = tl.where(mask, v, 0.0)
    total = tl.sum(v, axis=0)
    result = v / total
    tl.store(out_ptr + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent
        self.log2_exp = float(torch.log2(torch.tensor(float(exponent))).item())

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        BLOCK_N = triton.next_power_of_2(N)
        _pow_softmax_kernel[(x.shape[0],)](
            x, out, N, self.log2_exp, BLOCK_N=BLOCK_N
        )
        return out
