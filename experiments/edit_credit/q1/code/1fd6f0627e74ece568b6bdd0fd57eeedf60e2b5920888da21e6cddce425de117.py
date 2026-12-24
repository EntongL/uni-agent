import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    H, W,
    pt, pb, pl, pr,
    Hs, Ws,
    NT,
    BR: tl.constexpr, BC: tl.constexpr,
):
    # Fixed small grid (256 programs); each program loops the full
    # (plane, tile) space and writes every output element exactly once.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    for t in tl.range(0, NT):
        o = t // (pid0 * pid1)
        q = t % (pid0 * pid1)
        rt = q // pid1
        ct = q % pid1

        r = rt * BR + tl.arange(0, BR)
        c = ct * BC + tl.arange(0, BC)
        rs = r - pt
        cs = c - pl
        valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        src_idx = tl.where(valid, rs * W + cs, 0)

        x_val = tl.load(x_ptr + o * H * W + src_idx, mask=valid, other=0.0)
        s_val = tl.where(x_val > 0.0, 1.0, tl.where(x_val < 0.0, -1.0, 0.0))
        tl.store(out_ptr + o * Hs * Ws + r * Ws + c, s_val)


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
        nplanes = B * C
        NT = nplanes * triton.cdiv(Hs, BR) * triton.cdiv(Ws, BC)
        grid = (16, 16)
        _pad_sign_kernel[grid](x, out, H, W, pt, pb, pl, pr, Hs, Ws, NT,
                               BR=BR, BC=BC)
        return out
