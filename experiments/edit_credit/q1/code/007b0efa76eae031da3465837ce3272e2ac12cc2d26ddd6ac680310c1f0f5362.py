import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    H, W, Hs, Ws,
    pt, pb, pl, pr,
    BR: tl.constexpr,
):
    # One program per (plane, 1-D output chunk).  Tensor accesses are 1-D and
    # elementwise; masked loads/stores are safe for 1-D tensors.
    o = tl.program_id(0)   # plane index in [0, B*C)
    k = tl.program_id(1)   # 1-D chunk index in [0, cdiv(Hs*Ws, BR))

    idx = k * BR + tl.arange(0, BR)
    m = idx < Hs * Ws

    r = idx // Ws
    c = idx % Ws
    rs = r - pt
    cs = c - pl
    vin = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
    src = tl.where(vin, rs * W + cs, 0)

    x_val = tl.load(x_ptr + o * H * W + src, mask=vin, other=0.0)
    s_val = tl.where(x_val > 0.0, 1.0, tl.where(x_val < 0.0, -1.0, 0.0))
    tl.store(out_ptr + o * Hs * Ws + idx, s_val, mask=m)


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

        BR = 1024
        nplanes = B * C
        grid = (nplanes, triton.cdiv(Hs * Ws, BR))
        _pad_sign_kernel[grid](x, out, H, W, Hs, Ws, pt, pb, pl, pr, BR=BR)
        return out
