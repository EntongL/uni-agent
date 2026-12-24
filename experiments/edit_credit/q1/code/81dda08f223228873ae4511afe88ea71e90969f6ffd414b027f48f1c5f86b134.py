import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ps_mean_gather(in_ptr, out_ptr,
                    Cin, HW, W, Wr, r, r2, spatial_flat,
                    BHW_in, invC,
                    BLOCK_O: tl.constexpr,
                    BC: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    o_ok = offs_o < spatial_flat
    ho = offs_o // Wr
    wo = offs_o % Wr
    ri = ho // r
    ci = wo // r
    sub = (ho % r) * r + (wo % r)

    offs_c = tl.arange(0, BC)[:, None]
    oc_ok = o_ok[None, :]
    # in[b, ch, ri, ci] flat offset = b*Cin*HW + ch*HW + ri*W + ci ; ch = c*r2 + sub[o]
    offs = (pid_b * BHW_in
            + (offs_c * r2 + sub[None, :]) * HW
            + ri[None, :] * W + ci[None, :])
    m = (offs_c < Cin // r2) & oc_ok
    v = tl.load(in_ptr + offs, mask=m, other=0.0)
    s = tl.sum(v, axis=0) * invC

    tl.store(out_ptr + pid_b * spatial_flat + offs_o, s, mask=o_ok)


def _npow2(v):
    n = 1
    while n < v:
        n = n * 2
    return n


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        r = self.r
        B, Cin, H, W = x.shape
        r2 = r * r
        C = Cin // r2
        Hr = H * r
        Wr = W * r
        spatial_flat = Hr * Wr
        HW = H * W

        out = torch.empty((B, 1, Hr, Wr), device=x.device, dtype=x.dtype)
        out_flat = out.view(B, spatial_flat)

        BC = _npow2(C)
        BLOCK_O = 32
        invC = 1.0 / C

        grid = (B, (spatial_flat + BLOCK_O - 1) // BLOCK_O)
        _ps_mean_gather[grid](
            x, out_flat,
            Cin, HW, W, Wr, r, r2, spatial_flat,
            Cin * HW, invC,
            BLOCK_O=BLOCK_O, BC=BC,
        )
        return out
