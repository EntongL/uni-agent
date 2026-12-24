import torch
import triton
import triton.language as tl


# f32 bit patterns
_POS_INF_BITS = 0x7F800000  # +inf
_FMAX_BITS = 0x7F7FFFFF     # torch.finfo(float32).max == 3.4028234663852886e+38
_NEG_MAX_BITS = 0xFF7FFFFF  # -fmax


@triton.jit
def _add_nannum_scale_kernel(Xp, Yp, Op, n_elem, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(Xp + offs, mask=mask)
    y = tl.load(Yp + offs, mask=mask)
    s = x + y

    signbit = (s.to(tl.int32, bitcast=True) >> 31) & 1
    absbits = s.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    posinf = (absbits == 0x7F800000)
    isnan = (absbits > 0x7F800000)
    special = posinf | isnan

    # nan_to_num defaults: pos-inf -> +fmax, neg-inf -> -fmax,
    # pos-nan -> +0.0, neg-nan -> -0.0 (== 0)
    fmax = 3.4028234663852886e+38
    fmaxb = fmax.to(tl.int32, bitcast=True)
    outb = tl.where(special & (signbit == 0), fmaxb, s.to(tl.int32, bitcast=True))
    outb = tl.where(special & (signbit != 0), 0, outb)
    o = outb.to(tl.float32, bitcast=True)

    tl.store(Op + offs, o * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _add_nannum_scale_kernel[grid](x, y, out, n_elem, self.scale_factor,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
