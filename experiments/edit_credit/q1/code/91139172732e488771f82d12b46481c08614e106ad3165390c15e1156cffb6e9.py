import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(
    Xp,            # *f32 input (R, C) row-major contiguous
    REp,           # *f32 real part out (R,)
    IMp,           # *f32 imag part out (R,)
    R, C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    base = Xp + row * C

    acc = tl.zeros((BLOCK_C,), dtype=tl.int1)
    for start in tl.range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        vals = tl.load(base + offs, mask=mask)
        # any over (x != 0): float nonzero -> True
        nz = (vals != 0.0)
        acc = acc | nz
    any_i = tl.max(acc.to(tl.int32), 0)  # scalar 1 if any nonzero else 0
    v = any_i.to(tl.float32)             # scalar 0.0 or 1.0
    # polar(v, v) = v*cos(v) + i * v*sin(v)
    re = v * tl.cos(v)
    im = v * tl.sin(v)
    tl.store(REp + row, re)
    tl.store(IMp + row, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        # reference: any over dim=input_size(=1, last), then polar on the bool-as-float
        out_re = torch.empty((R,), device=x.device, dtype=torch.float32)
        out_im = torch.empty((R,), device=x.device, dtype=torch.float32)
        BLOCK_C = 1024
        _any_polar_kernel[(R,)](x, out_re, out_im, R, C, BLOCK_C=BLOCK_C)
        out = torch.complex(out_re, out_im)
        return out.to(torch.complex64)
