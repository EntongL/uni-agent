import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    TILE: tl.constexpr,
):
    """out[c,h,w] = exp(tanh(x[c,h,w])) / sum_{c'} exp(tanh(x[c',h,w])).

    x is contiguous [C, H, W]; for a fixed (h,w) the C slice is strided by H*W.
    The reduction dim is C (small, e.g. 3) which fits one register tile.
    Each program strides over (h,w) positions with a fixed grid, looping tiles
    via tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total_hw = H * W
    offs_c = tl.arange(0, TILE)
    cmask = offs_c < C

    for it in range(pid, total_hw, nprog):
        hw = it
        h = hw // W
        w = hw % W
        off_hw = h * W + w

        base = off_hw  # + c*(H*W)
        ptrs = x_ptr + (offs_c * (H * W)) + base
        vals = tl.load(ptrs, mask=cmask, other=float("-inf"))
        t = tl.tanh(vals)
        m = tl.max(t)
        e = tl.exp(t - m)
        denom = tl.sum(e)
        out = e / denom
        tl.store(out_ptr + (offs_c * (H * W)) + base, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W = x.shape
        out = torch.empty_like(x)
        tile_c = triton.next_power_of_2(C)
        grid = (256,)
        _tanh_softmax_kernel[grid](x, out, C, H, W, TILE=tile_c)
        return out
