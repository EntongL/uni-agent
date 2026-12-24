import torch
import triton
import triton.language as tl


@triton.jit
def _kern_add_n2n_scale(xp, yp, op, n, scale, IS_FP16: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(xp + offs, mask=m)
    y = tl.load(yp + offs, mask=m)

    # torch.add elementwise, computed natively (== torch.add bit-for-bit).
    s = x + y

    # IEEE-754 special-value classification via one fp32 bitcast (exact for any
    # element dtype: fp32 native; fp16/bf16 specials round-trip exactly).
    #   NaN   : bit31==1 and 0x80000000 < bits < 0xFF800000
    #   +Inf  : 0x7F800000 ; -Inf : 0xFF800000
    f = s.to(tl.float32)
    b = f.to(tl.uint32, bitcast=True)
    isnan = (b > 0x80000000) & (b < 0xFF800000)
    posinf = (b == 0x7F800000)
    neginf = (b == 0xFF800000)
    spec = isnan | posinf | neginf

    if IS_FP16:
        # torch.nan_to_num float16: nan->0, +inf->+65504, -inf->-65504 (exact).
        sp = tl.where(isnan, 0.0, tl.where(posinf, 65504.0, tl.where(neginf, -65504.0, s)))
    else:
        # torch.nan_to_num float32: nan->0, +inf->+FLT_MAX, -inf->-FLT_MAX (exact).
        sp = tl.where(isnan, 0.0,
                      tl.where(posinf, 3.4028234663852886e38,
                               tl.where(neginf, -3.4028234663852886e38, s)))
    s = tl.where(spec, sp, s)
    s = s * scale
    tl.store(op + offs, s, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        scale = float(self.scale_factor)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _kern_add_n2n_scale[grid](x, y, out, N, scale,
                                  (x.dtype == torch.float16), BLOCK_SIZE=BLOCK_SIZE)
        return out
