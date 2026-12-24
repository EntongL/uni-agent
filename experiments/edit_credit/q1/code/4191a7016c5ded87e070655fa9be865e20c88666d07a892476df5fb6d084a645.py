import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld

_LOG2E = 1.4426950408889634


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements,
                      power_exponent, scale_pow,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    # ln(x) exact in fp32 via log2e*log2(x) (log2e*log2(x) round-trips);
    # fp32(e*ln(x)) exact -> exp2 arg == powf(x,e) expf arg (e even integer, p in (-126,126)).
    e_f32 = tl.cast(power_exponent, tl.float32)
    a = _LOG2E * tld.log2(xf)
    b = e_f32 * a
    xp = tld.exp2(b)
    rounded = tld.rint(xp * scale_pow) / scale_pow
    tl.store(out_ptr + offsets, rounded.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        scale_pow = float(10 ** self.round_decimals)
        _pow_round_kernel[grid](x_in, out, n,
                                float(self.power_exponent), scale_pow,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
