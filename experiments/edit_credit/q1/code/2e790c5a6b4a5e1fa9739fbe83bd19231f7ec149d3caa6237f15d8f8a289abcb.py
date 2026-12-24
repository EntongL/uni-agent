import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_xent_kernel(X, Target, OUT, C, HW, B, NPIX, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
    # Single fused kernel: gelu + cross-entropy loss, fully reduced.
    # X layout: [B, C, HW] contiguous. Target layout: [B, HW].
    # grid: (256, 1). Each program loops over all class blocks and a strided
    # subset of positions, accumulating the full NLL sum, then atomic-adds it
    # into the single-element OUT.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    po = tl.arange(0, BLOCK_P)
    cm = tl.arange(0, BLOCK_C)

    acc = 0.0
    for cblk in range(0, C, BLOCK_C):
        offs_c = cblk + cm
        c_mask = offs_c < C
        for start in range(pid * BLOCK_P, NPIX, num * BLOCK_P):
            offs_p = start + po
            p_mask = offs_p < NPIX
            b = offs_p // HW
            within = offs_p % HW
            addr = b[None, :] * (C * HW) + offs_c[:, None] * HW + within[None, :]
            lm = c_mask[:, None] & p_mask[None, :]
            x = tl.load(X + addr, mask=lm, other=float('-inf'))
            x = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))  # gelu
            x = tl.where(c_mask[:, None], x, float('-inf'))

            t = tl.load(Target + offs_p, mask=p_mask, other=0).to(tl.int64)
            xm = tl.max(x, axis=0)
            esum = tl.sum(tl.exp(x - xm), axis=0)
            lse = xm + tl.log(esum)
            xt = tl.sum(tl.where(offs_c[:, None] == t[None, :], x, 0.0), axis=0)
            loss = lse - xt
            acc += tl.sum(tl.where(p_mask, loss, 0.0))
    tl.atomic_add(OUT, acc)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        B, C, H, W = x.shape
        HW = H * W
        NPIX = B * HW
        out = torch.zeros(1, device=device, dtype=x.dtype)
        _gelu_xent_kernel[(256, 1)](x, target, out, C, HW, B, NPIX,
                                    BLOCK_P=64, BLOCK_C=32)
        return out[0] / NPIX
