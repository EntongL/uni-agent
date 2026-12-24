import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    src_ptr, dst_ptr,
    H, W, Hs, Ws,
    pt, pb, pl, pr,
    B, C,
    BR: tl.constexpr, BC: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1)
    ro = r * BR + tl.arange(0, BR)
    co = c * BC + tl.arange(0, BC)
    # true replicate-pad source coordinate
    hs = ro - pt
    ws = co - pl
    src_ok = (hs >= 0) & (hs < H) & (ws >= 0) & (ws < W)
    # clamp the source index into a valid element so the load is always in-bounds
    hs_c = tl.where(hs < 0, 0, hs)
    ws_c = tl.where(ws < 0, 0, ws)
    hs_c = tl.where(hs_c >= H, H - 1, hs_c)
    ws_c = tl.where(ws_c >= W, W - 1, ws_c)
    src_off = hs_c * W + ws_c
    base = ro * Ws + co  # offset within the (b, ch) plane
    # iterate output planes (b, ch) in a single 1-D loop over [0, B*C)
    for o in tl.range(0, B * C):
        plane_src = o * H * W
        plane_dst = o * Hs * Ws
        s = tl.load(src_ptr + plane_src + src_off)
        s = tl.where(src_ok, s, 0.0)
        v = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))
        tl.store(dst_ptr + plane_dst + base, v)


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

        # fixed grid of 256 programs (16 x 16), tile rows/cols within a plane,
        # loop over planes; total programs stays well below the 65535 coreDim cap.
        BC = 16
        BR = max(1, min(16, (16 * 16) // max(1, BC)))
        grid = (triton.cdiv(Hs, BR), triton.cdiv(Ws, BC))
        assert grid[0] * grid[1] <= 65535
        _pad_sign_kernel[grid](x, out, H, W, Hs, Ws, pt, pb, pl, pr,
                               B, C, BR=BR, BC=BC)
        return out
