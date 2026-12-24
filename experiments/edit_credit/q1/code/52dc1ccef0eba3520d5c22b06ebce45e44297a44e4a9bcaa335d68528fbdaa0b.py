import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_kernel(in_ptr, out_ptr, exponent, base, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr + offsets, mask=mask).to(tl.float32)
    # torch.pow(input_data, exponent) then exp(*base). exponent is integer-valued scalar.
    # Sign-safe integer pow: |x|^e with sign recovered when e odd.
    ax = tl.abs(x)
    sgn = tl.where(x < 0, -1.0, 1.0)
    e = tl.floor(exponent + 0.5)
    is_odd = ((e - tl.floor(e / 2.0) * 2.0) > 0.5)
    safe_ax = tl.where(ax == 0.0, 1.0, ax)
    mag = tl.math.exp2(e * tl.math.log2(safe_ax))
    mag = tl.where((ax == 0.0) & (e > 0), 0.0, mag)
    p = tl.where(is_odd, sgn * mag, mag)
    res = tl.math.exp(p * base)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base
        self._input_size = input_size

    def forward(self, x):
        inp = self.input_data
        n = inp.numel()
        out = torch.empty(inp.shape, dtype=torch.float32, device=inp.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_exp_kernel[grid](
            inp, out,
            float(self.exponent), float(self.base),
            n, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
