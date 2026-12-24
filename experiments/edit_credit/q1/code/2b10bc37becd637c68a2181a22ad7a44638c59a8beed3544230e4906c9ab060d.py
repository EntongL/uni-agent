import torch
import torch.nn as nn
import triton
import triton.language as tl


# PixelShuffle(upscale_factor=r) followed by torch.mean(dim=1, keepdim=True)
#
# Input : x[b, c_in, h, w] with c_in = C * r * r
# PixelShuffle -> y[b, c, h*r+dh, w*r+dw] = x[b, c*r*r + dh*r + dw, h, w]
# mean over dim=1 (c): out[b, 0, H'*oh, W'*ow] where H'=h*r...
#   out[b, 0, oh, ow] = mean over c of x[b, c*r*r + (oh % r)*r + (ow % r), oh//r, ow//r]
#
# Output shape: [B, 1, H*r, W*r]


@triton.jit
def _ps_mean_kernel(
    X,            # *fp32 input  [B, C*r*r, H, W]
    OUT,          # *fp32 output [B, 1, H*r, W*r]
    B, C_in, H, W, R, C,       # C_in = C * R * R
    HI2,          # H*R
    WI2,          # W*R
    HI_STRIDE_B,  # element stride for moving +1 in batch within input
    HI_STRIDE_CH, # element stride for moving +1 in channel within input
    HI_STRIDE_H,  # element stride for moving +1 in h within input
    HI_STRIDE_W,  # element stride for moving +1 in w within input
    O_STRIDE_B,   # output batch stride
    O_STRIDE_HO,  # output oh stride
    O_STRIDE_WO,  # output ow stride
    INV_C,        # 1.0 / C
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    oh0 = ph * BLOCK_H
    ow0 = pw * BLOCK_W

    oh_off = oh0 + tl.arange(0, BLOCK_H)
    ow_off = ow0 + tl.arange(0, BLOCK_W)

    # per output pixel: dh = oh % R, dw = ow % R, h = oh // R, w = ow // R
    dh = oh_off % R          # [BH]
    dw = ow_off % R          # [BW]
    h = oh_off // R          # [BH]
    w = ow_off // R          # [BW]

    # base offset for batch b
    base = b * HI_STRIDE_B

    hcol = tl.broadcast_to(h[:, None], (BLOCK_H, 1))
    wrow = tl.broadcast_to(w[None, :], (1, BLOCK_W))
    dhc = tl.broadcast_to(dh[:, None], (BLOCK_H, 1))
    dwr = tl.broadcast_to(dw[None, :], (1, BLOCK_W))

    # channel residual term: dh*R + dw  (broadcasts over [BH,BW])
    resid = dhc * R + dwr

    # spatial addr part shared across c: h*HS + w*WS + base
    sp = base + hcol * HI_STRIDE_H + wrow * HI_STRIDE_W

    total = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    # mask on spatial extent of output (always full here, but keep safe)
    mask_hw = (oh_off[:, None] < HI2) & (ow_off[None, :] < WI2)

    for c in tl.range(0, C):
        ch = c * (R * R) + resid
        addr = sp + ch * HI_STRIDE_CH
        val = tl.load(X + addr, mask=mask_hw, other=0.0)
        total += val

    total = total * INV_C

    # output addr: b*O_SB + 0*O_SC + oh*O_SH + ow*O_SW
    obase = b * O_STRIDE_B
    oaddr = obase + oh_off[:, None] * O_STRIDE_HO + ow_off[None, :] * O_STRIDE_WO
    tl.store(OUT + oaddr, total, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = int(upscale_factor)

    def forward(self, x):
        r = self.r
        B, C_in, H, W = x.shape
        C = C_in // (r * r)
        HI2 = H * r
        WI2 = W * r

        x = x.contiguous()
        out = torch.empty((B, 1, HI2, WI2), dtype=x.dtype, device=x.device)

        # input strides (elements)
        hi_stride_b = C_in * H * W
        hi_stride_ch = H * W
        hi_stride_h = W
        hi_stride_w = 1

        o_stride_b = HI2 * WI2
        o_stride_ho = WI2
        o_stride_wo = 1

        BLOCK_H = 8
        BLOCK_W = 8

        grid = (B, triton.cdiv(HI2, BLOCK_H), triton.cdiv(WI2, BLOCK_W))

        _ps_mean_kernel[grid](
            x, out,
            B, C_in, H, W, r, C,
            HI2, WI2,
            hi_stride_b, hi_stride_ch, hi_stride_h, hi_stride_w,
            o_stride_b, o_stride_ho, o_stride_wo,
            1.0 / float(C),
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


# ---- numeric self-test vs reference (torch-only, for local reasoning only) ----
if __name__ == "__main__":
    torch.manual_seed(0)
    import torch.nn.functional as F

    def ref(x, uf):
        return torch.mean(F.pixel_shuffle(x, uf), dim=1, keepdim=True)

    uf = 2
    xi = torch.randn(16, 16 * uf * uf, 16, 16)
    cand = ModelNew(uf)(xi.to("cpu"))
    truth = ref(xi.to("cpu"), uf)
    print("shape cand", tuple(cand.shape), "truth", tuple(truth.shape))
    print("max abs diff", (cand - truth).abs().max().item())
