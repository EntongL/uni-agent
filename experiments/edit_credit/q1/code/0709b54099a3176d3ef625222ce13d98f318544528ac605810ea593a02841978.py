import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_fused_kernel(IN_PTR, OUT_PTR, numel, base,
                          EXPONENT: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(IN_PTR + offs, mask=mask)

    # Compute x^EXPONENT where EXPONENT is a compile-time constant
    # Unroll multiplication
    acc = tl.full([BLOCK_SIZE], 1.0, dtype=x.dtype)
    for _i in tl.static_range(EXPONENT):
        acc = acc * x

    y = acc * base
    y = tl.exp(y)

    tl.store(OUT_PTR + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base

    def forward(self, x):
        inp = self.input_data
        numel = inp.numel()
        exponent = int(self.exponent)
        base = float(self.base)

        out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)

        _pow_exp_fused_kernel[grid](
            inp, out, numel, base,
            EXPONENT=exponent, BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
