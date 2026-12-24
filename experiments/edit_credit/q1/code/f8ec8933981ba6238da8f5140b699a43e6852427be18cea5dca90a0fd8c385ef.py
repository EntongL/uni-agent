import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    pt, pb, pl, pr,
    Hs, Ws,
    BR: tl.constexpr, BC: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    i = tl.program_id(2)

    src_off = b * C * H * W + c * H * W
    dst_off = b * C * Hs * Ws + c * Hs * Ws

    for s in tl.range(0, Hs * Ws, BR * BC):
        r = s // BC
        cc = s % BC
        src_r = r - pt
        src_c = cc - pl
        valid = (src_r >= 0) & (src_r < H) & (src_c >= 0) & (src_c < W)
        src_idx = tl.where(valid, src_r * W + src_c, 0)
        x_val = tl.load(x_ptr + src_off + src_idx, mask=valid, other=0.0)
        s_val = tl.where(x_val > 0.0, 1.0, tl.where(x_val < 0.0, -1.0, 0.0))
        tl.store(out_ptr + dst_off + s, s_val)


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

        BR = 16
        BC = 16
        grid = (B, C, triton.cdiv(Hs * Ws, BR * BC))
        _pad_sign_kernel[grid](x, out, B, C, H, W, pt, pb, pl, pr, Hs, Ws,
                               BR=BR, BC=BC)
        return out
