import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(x_ptr, out_ptr, sf, HW, C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Single fused kernel. Each program owns a contiguous span of (h,w) positions.
    #   out[c, hw] = x[c, hw] * sf * max_over_c( x[0..C-1, hw] )
    #   where hw = h*W + w is flattened and the tensor is contiguous (B,C,H,W).
    b = tl.program_id(0)
    hw0 = tl.program_id(1) * BLOCK_HW
    offs_hw = hw0 + tl.arange(0, BLOCK_HW)
    offs_hw_c = tl.broadcast_to(offs_hw[None, :], (C, BLOCK_HW))

    c = tl.arange(0, C)
    x_base = x_ptr + b * (C * HW) + offs_hw_c + c[:, None] * HW
    x_tile = tl.load(x_base)                       # [C, BLOCK_HW]
    mx = tl.max(x_tile, axis=0)                    # [BLOCK_HW] max over channel dim
    scale = sf * mx                                # [BLOCK_HW]
    out_tile = x_tile * scale[None, :]             # [C, BLOCK_HW]

    o_base = out_ptr + b * (C * HW) + offs_hw_c + c[:, None] * HW
    tl.store(o_base, out_tile)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        assert self.dims == 1, "reference reduces over dim 1 (channels)"
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        BLOCK_HW = 1024
        n_blocks = triton.cdiv(HW, BLOCK_HW)
        grid = (B, n_blocks)

        _maxmul_kernel[grid](x, out, float(self.scaling_factor), HW, C=C, BLOCK_HW=BLOCK_HW)
        return out
