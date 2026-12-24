import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    src_ptr, dst_ptr,
    H, W, Hs, Ws,
    pt, pb, pl, pr,
):
    pid = tl.program_id(0)
    # pid indexes the output element in row-major (b, ch, ro, co) order
    plane = pid // (Hs * Ws)          # b*C + ch
    off = pid % (Hs * Ws)
    ro = off // Ws
    co = off % Ws
    # true replicate-pad source coordinate
    hs = ro - pt
    ws = co - pl
    # clamp into a valid element so the load is always in-bounds;
    # zero the element later when it was actually a pad region.
    hs_c = tl.where(hs < 0, 0, hs)
    ws_c = tl.where(ws < 0, 0, ws)
    hs_c = tl.where(hs_c >= H, H - 1, hs_c)
    ws_c = tl.where(ws_c >= W, W - 1, ws_c)
    src_off = plane * (H * W) + hs_c * W + ws_c
    s = tl.load(src_ptr + src_off)
    inb = (hs >= 0) & (hs < H) & (ws >= 0) & (ws < W)
    s = tl.where(inb, s, 0.0)
    v = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))
    tl.store(dst_ptr + pid, v)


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

        n = B * C * Hs * Ws
        grid = (n,)
        _pad_sign_kernel[grid](x, out, H, W, Hs, Ws, pt, pb, pl, pr)
        return out
