import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_xent_kernel(X, Target, OUT, C, HW, B, NPIX, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
    # Single fused kernel: gelu + cross-entropy loss.
    # X layout: [B, C, HW] contiguous. Target layout: [B, HW].
    # grid: (cdiv(NPIX, BLOCK_P), cdiv(C, BLOCK_C)).
    # Each program handles BLOCK_P positions x BLOCK_C classes and writes the
    # partial sum of per-position NLL for its class block into OUT.
    pid = tl.program_id(0)
    cblk = tl.program_id(1)
    num = tl.num_programs(0)

    po = tl.arange(0, BLOCK_P)
    cm = tl.arange(0, BLOCK_C)
    offs_c = cblk * BLOCK_C + cm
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
        ps = tl.sum(tl.where(p_mask, loss, 0.0))
        tl.atomic_add(OUT + cblk, ps)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        B, C, H, W = x.shape
        HW = H * W
        NPIX = B * HW
        n = B * C * HW
        out = torch.zeros(triton.cdiv(C, 32), device=device, dtype=x.dtype)
        grid = (256, triton.cdiv(C, 32))
        _gelu_xent_kernel[grid](x, target, out, C, HW, B, NPIX,
                                BLOCK_P=64, BLOCK_C=32)
        return out.sum() / NPIX
