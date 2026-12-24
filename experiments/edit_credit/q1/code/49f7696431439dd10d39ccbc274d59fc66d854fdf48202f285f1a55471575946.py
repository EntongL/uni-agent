import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    N, H, W,
    KR: tl.constexpr, KC: tl.constexpr, CC: tl.constexpr,
    dH, dW, padT, padL, sH, sW,
    OTH, OTW,
    BLOCK_W: tl.constexpr,
):
    # program 0: fixed (n, ih) row -> r = n*OTH + ih
    # program 1: block of ik (OTW) outputs
    r = tl.program_id(0)
    ib = tl.program_id(1)
    n = r // OTH
    ih = r % OTH

    ik_base = ib * BLOCK_W
    offs = ik_base + tl.arange(0, BLOCK_W)
    ik_mask = offs < OTW

    acc = tl.full((BLOCK_W,), 1.0, tl.float32)

    # padded-top for this output row (scalar): ph_base = ih*sH - padT
    ph_base = ih * sH - padT
    # nn.Unfold dim-1 layout is C-major then KR then KC; iterate in that order so
    # the multiplied set matches the reference exactly.
    for c in tl.static_range(CC):
        for cr in tl.static_range(KR):
            ph = ph_base + cr * dH  # scalar
            ph_ok = (ph >= 0) & (ph < H)
            for cc in tl.static_range(KC):
                pw = offs * sW - padL + cc * dW  # vector over ik
                pw_ok = (pw >= 0) & (pw < W)
                ok = ph_ok & pw_ok & ik_mask
                ptr = x_ptr + ((n * CC + c) * H + ph) * W + pw
                val = tl.load(ptr, mask=ok, other=0.0)
                acc = acc * val.to(tl.float32)

    out_idx = n * (OTH * OTW) + ih * OTW + offs
    tl.store(out_ptr + out_idx, acc, mask=ik_mask)


class ModelNew(nn.Module):
    """Triton reimplementation of:
        nn.Unfold(kernel_size, dilation, padding, stride)  ->  torch.prod(dim=1)
    returning shape (N, OTH*OTW, 1).

    out[n, ih, ik] = prod_{c,cr,cc} xpad[n, c, ih*sH+cr*dH-padT, ik*sW+cc*dW-padL]
    where xpad is x zero-padded.  The product is accumulated in fp32 (matching the
    reference, which multiplies float32 window values), so padded zeros drive the
    boundary products to exactly 0 as in the reference.
    """

    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.KR, self.KC = (int(v) for v in kernel_size)
        self.dH, self.dW = (int(v) for v in dilation)
        self.padT, self.padL = (int(v) for v in padding)
        self.sH, self.sW = (int(v) for v in stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        KR, KC, dH, dW = self.KR, self.KC, self.dH, self.dW
        padT, padL, sH, sW = self.padT, self.padL, self.sH, self.sW
        OTH = (H + 2 * padT - (KR - 1) * dH - 1) // sH + 1
        OTW = (W + 2 * padL - (KC - 1) * dW - 1) // sW + 1

        out = torch.empty((N, OTH * OTW, 1), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (N * OTH, triton.cdiv(OTW, BLOCK_W))
        _unfold_prod_kernel[grid](
            x, out,
            N, H, W,
            KR=KR, KC=KC, CC=C,
            dH=dH, dW=dW, padT=padT, padL=padL, sH=sH, sW=sW,
            OTH=OTH, OTW=OTW,
            BLOCK_W=BLOCK_W,
        )
        return out
