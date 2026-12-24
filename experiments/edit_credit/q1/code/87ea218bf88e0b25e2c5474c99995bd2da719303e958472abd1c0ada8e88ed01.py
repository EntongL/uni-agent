import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(
    Xp,            # *f32 input (R, C) row-major contiguous
    Op,            # *f32 interleaved complex64 storage viewed as f32, logical (R, 2)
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
    obase = Op + row * 2
    tl.store(obase, re)
    tl.store(obase + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        # complex64 out (R,); its float32 view is interleaved (R, 2) [re, im]
        out_c = torch.empty((R,), device=x.device, dtype=torch.complex64)
        out_f32 = out_c.view(torch.float32)  # (R, 2) contiguous, no copy
        BLOCK_C = 1024
        _any_polar_kernel[(R,)](x, out_f32, R, C, BLOCK_C=BLOCK_C)
        return out_c
