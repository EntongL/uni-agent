import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    C, H, W, OH, OW,
    KS_H, KS_W, DH, DW, PH, PW, SH, SW,
    BPOW, CPOW, KHP, KWP,
):
    b = tl.program_id(0)
    pid1 = tl.program_id(1)
    OHp = (OH + BPOW - 1) // BPOW
    oh_t = pid1 // OHp
    ow_t = pid1 % OHp
    OHc = OHp * BPOW
    OWc = OHp * BPOW

    cvec = tl.arange(0, CPOW)
    ky = tl.arange(0, KHP)
    kx = tl.arange(0, KWP)
    oh0 = tl.arange(0, BPOW)
    ow0 = tl.arange(0, BPOW)

    ohg = oh_t * BPOW + oh0
    owg = ow_t * BPOW + ow0
    okpos = (ohg < OH) & (owg < OW)
    okpos3 = tl.broadcast_to(okpos[None, None, :], (BPOW, BPOW, CPOW))

    top_h = ohg * SH + ky * KS_H + DH
    left_w = owg * SW + kx * KS_W + DW
    top_h2 = tl.broadcast_to(top_h[:, None, None], (BPOW, KHP, CPOW))
    left_w2 = tl.broadcast_to(left_w[None, :, None], (BPOW, KWP, CPOW))

    src = tl.load(
        x_ptr + ((b * C + cvec)[None, None, :] * H * W)
              + (top_h2 + cvec[None, None, :]) * 0 + (top_h2 * W + left_w2),
        mask=okpos3, other=0.0,
    )
    src = tl.where(okpos3, src, 1.0)

    a = tl.prod(src, axis=2)
    a = tl.reshape(a, (BPOW, KHP * KWP))
    val = tl.prod(a, axis=1)

    o = ((b * OH + ohg) * OW + owg).to(out_ptr.dtype)
    tl.store(out_ptr + o, val, mask=okpos)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.KH = int(kernel_size[0]); self.KW = int(kernel_size[1])
        self.DH = int(dilation[0]); self.DW = int(dilation[1])
        self.PH = int(padding[0]); self.PW = int(padding[1])
        self.SH = int(stride[0]); self.SW = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.KH, self.KW
        DH, DW = self.DH, self.DW
        PH, PW = self.PH, self.PW
        SH, SW = self.SH, self.SW
        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        dev = x.device
        out = torch.empty((B, OH * OW), dtype=x.dtype, device=dev)

        KHP = triton.next_power_of_2(KH)
        KWP = triton.next_power_of_2(KW)
        CPOW = triton.next_power_of_2(C)
        Bp = triton.next_power_of_2(B)

        OHc = OH
        OWc = OW
        while (OHc * OWc * Bp) > 65535:
            if OHc >= OWc:
                OHc = OHc // 2
            else:
                OWc = OWc // 2
        OHc = max(1, OHc)
        OWc = max(1, OWc)
        OHp = triton.next_power_of_2(OHc)
        OWp = triton.next_power_of_2(OWc)
        BPOW = max(OHp, OWp)

        OHp = (OH + BPOW - 1) // BPOW
        OWp = (OW + BPOW - 1) // BPOW
        p1 = Bp * OHp * OWp
        grid = (Bp, p1)
        _unfold_prod_kernel[grid](
            x, out, B, C, H, W, OH, OW,
            KH, KW, DH, DW, PH, PW, SH, SW,
            BPOW, CPOW, KHP, KWP,
        )
        return out
