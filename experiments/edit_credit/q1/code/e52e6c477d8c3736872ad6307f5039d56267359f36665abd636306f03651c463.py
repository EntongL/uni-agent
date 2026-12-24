import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask)

    # cumsum along the row (axis 0 of the 1D block)
    cs = tl.cumsum(x, axis=0)

    # softplus: log(1 + exp(cs))
    # numerically stable: for large cs, softplus ~= cs
    sp = tl.where(cs > 20.0, cs, tl.log(1.0 + tl.exp(cs)))

    out_base = out_ptr + row * N
    tl.store(out_base + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)

        _softplus_kernel[(M,)](
            x, out,
            M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
