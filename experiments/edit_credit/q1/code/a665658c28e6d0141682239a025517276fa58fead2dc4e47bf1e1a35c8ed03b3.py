import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    x_ptr,
    out_ptr,
    C, N,
    TILE: tl.constexpr,
):
    """Row-major 2D [N, C]. out[n,c] = exp(tanh(x[n,c])) / sum_{c'} exp(tanh(x[n,c'])).

    Reduction dim is C (dim=1, small e.g. 3) which fits one register tile.
    Each program strides over rows N with a fixed grid, looping tiles via
    tl.num_programs(0).
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs_c = tl.arange(0, TILE)
    cmask = offs_c < C

    for n in range(pid, N, nprog):
        base = n * C
        vals = tl.load(x_ptr + base + offs_c, mask=cmask, other=float("-inf"))
        t = tl.tanh(vals)
        m = tl.max(t)
        e = tl.exp(t - m)
        denom = tl.sum(e)
        out = e / denom
        tl.store(out_ptr + base + offs_c, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        tile_c = triton.next_power_of_2(C)
        grid = (256,)
        _tanh_softmax_kernel[grid](x, out, C, N, TILE=tile_c)
        return out
