import torch
import torch.nn as nn
import triton
import triton.language as tl


# x layout contiguous (N, C, HW...). For a fixed plane index nc = n*C + c the
# HW spatial values are contiguous starting at nc*HW. weight[c] with c = nc % C.
@triton.jit
def _where_prelu_planes(
    X, W, OUT,
    HW, C, HWB,
    BLOCK_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)   # spatial block within one plane
    nc = tl.program_id(1)      # plane index in [0, N*C)
    c = nc % C
    w_scalar = tl.load(W + c)
    plane_base = nc * HW
    offs = pid_s * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inner_mask = offs < HW
    ptr = plane_base + offs
    xv = tl.load(X + ptr, mask=inner_mask)
    res = tl.where(xv > 0, xv, w_scalar * xv)
    tl.store(OUT + ptr, res, mask=inner_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        weight = self.prelu.weight.reshape(-1)
        C = x.shape[1]
        HW = x.numel() // (x.shape[0] * C)   # spatial product, no python loop
        # round HW up to a multiple of BLOCK_SIZE so plane blocks stay aligned
        BLOCK_SIZE = 512
        HW_pad = ((HW + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        blocks_per_plane = HW_pad // BLOCK_SIZE
        NC = x.shape[0] * C
        grid = (blocks_per_plane, NC)
        _where_prelu_planes[grid](x, weight, out, HW, C, HW_pad, BLOCK_SIZE=BLOCK_SIZE)
        return out
