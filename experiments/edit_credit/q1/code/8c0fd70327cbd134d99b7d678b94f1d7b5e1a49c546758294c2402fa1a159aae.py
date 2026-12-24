import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    src_ptr, dst_ptr,
    H, W, Hs, Ws,
    pt, pb, pl, pr,
    BR: tl.constexpr, BC: tl.constexpr,
):
    # One program handles a single output tile of one (b, ch) plane.
    o = tl.program_id(0)      # plane index in [0, B*C)
    r = tl.program_id(1)      # row tile
    c = tl.program_id(2)      # col tile
    ro = r * BR + tl.arange(0, BR)
    co = c * BC + tl.arange(0, BC)

    hs = ro - pt
    ws = co - pl
    inb = (hs >= 0) & (hs < H) & (ws >= 0) & (ws < W)
    hs_c = tl.where(inb, hs, 0)
    ws_c = tl.where(inb, ws, 0)
    src_off = hs_c * W + ws_c

    plane_src = o * H * W
    plane_dst = o * Hs * Ws
    dst_off = plane_dst + ro * Ws + co

    # Constant-0 padding: out of bounds -> 0 (sign(0)=0); in bounds -> sign(src).
    tl.store(dst_ptr + dst_off, tl.zeros((BR, BC), tl.float32))
    v = tl.load(src_ptr + plane_src + src_off)
    v = tl.where(inb, v, 0.0)
    v = tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))
    tl.store(dst_ptr + dst_off, v)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        Hs = H + pt + pb
        Ws = W + pl + pr
        out = torch.empty((B, C, Hs, Ws), dtype=x.dtype, device=x.device)

        BR = 8
        BC = 8
        NRT = triton.cdiv(Hs, BR)
        NCT = triton.cdiv(Ws, BC)
        nplanes = B * C
        # flat 3-D grid; each coreDim stays below the 65535 cap
        grid = (nplanes, NRT, NCT)
        assert grid[0] <= 65535
        assert grid[1] <= 65535
        assert grid[2] <= 65535
        _pad_sign_kernel[grid](x, out, H, W, Hs, Ws, pt, pb, pl, pr, BR=BR, BC=BC)
        return out
