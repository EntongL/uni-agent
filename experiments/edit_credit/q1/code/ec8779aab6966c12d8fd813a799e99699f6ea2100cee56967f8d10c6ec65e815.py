import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_rne_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    """Elementwise round-half-to-even (banker's rounding), matching torch.round."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    fl = x.to(tl.float32)
    fl64 = x.to(tl.float64)
    f32 = tl.math.floor(fl)
    f64 = tl.math.floor(fl64)
    r32 = fl - f32
    r64 = fl64 - f64
    base = tl.where(r32 > 0.5, f32 + 1.0, f32)
    rne32 = tl.where(r32 == 0.5, tl.where((f32.to(tl.int32) & 1) == 0, f32, f32 + 1.0), base)
    base64 = tl.where(r64 > 0.5, f64 + 1.0, f64)
    rne64 = tl.where(r64 == 0.5, tl.where((f64.to(tl.int64) & 1) == 0, f64, f64 + 1.0), base64)
    out = tl.where(rne32 == rne64, rne32, rne64)
    tl.store(y_ptr + offs, out.to(x.dtype))


def _round_kernel(x: torch.Tensor, y: torch.Tensor, block_size: int) -> None:
    n = x.numel()
    x = x.contiguous()
    y = y.view_as(x)
    grid = ((n + block_size - 1) // block_size,)
    _round_rne_kernel[grid](x, y, BLOCK_SIZE=block_size)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        if n > 0:
            block_size = 128
            while block_size < 1024 and (block_size * 128) < n:
                block_size *= 2
            _round_kernel(x, y, block_size)
        return y
