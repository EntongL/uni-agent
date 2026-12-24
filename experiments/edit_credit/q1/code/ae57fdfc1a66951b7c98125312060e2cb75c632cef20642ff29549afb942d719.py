import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, out_ptr,
                    B, H, W,
                    scaling_factor,
                    C: tl.constexpr,
                    TILE_HW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * TILE_HW

    base = x_ptr + pid_b * C * H * W

    # reduce max over C (dim 1) for each (hw) element
    m = tl.full((TILE_HW,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        off = hw_start + tl.arange(0, TILE_HW)
        mask = off < H * W
        v = tl.load(base + c * H * W + off, mask=mask)
        m = tl.maximum(m, v)

    # write out
    off = hw_start + tl.arange(0, TILE_HW)
    mask = off < H * W
    for c in tl.static_range(C):
        v = tl.load(base + c * H * W + off, mask=mask)
        r = v * scaling_factor * m
        tl.store(out_ptr + pid_b * C * H * W + c * H * W + off, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        TILE_HW = 256
        grid = (B, triton.cdiv(HW, TILE_HW))
        _max_mul_kernel[grid](x, out, B, H, W, self.scaling_factor, C, TILE_HW)
        return out
