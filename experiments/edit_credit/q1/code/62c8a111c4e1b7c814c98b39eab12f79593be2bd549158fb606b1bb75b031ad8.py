import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bf16_round(v):
    # round-to-nearest-even into bf16, back to fp32
    return (v.to(tl.int32, bitcast=True) + 0x7FFF + ((v.to(tl.int32, bitcast=True)) >> 16)).to(
        tl.float32, bitcast=True)


@triton.jit
def _pad_sign_kernel(Xp, Op,
                     B, C, Ho, Wo,
                     Hs, Ws,
                     pad_l, pad_r, pad_t, pad_b,
                     NPROG, TOTAL,
                     BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    stride = NPROG * BLOCK_SIZE
    for base in tl.range(base, TOTAL, stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL

        # decompose flat output index (row-major: B, C, Ho, Wo)
        wo = offs % Wo
        t = offs // Wo
        ho = t % Ho
        t = t // Ho
        c = t % C
        b = t // C

        xo = b * C * Hs * Ws + c * Hs * Ws + (ho - pad_t) * Ws + (wo - pad_l)
        inb = mask & (ho >= pad_t) & (ho < pad_t + Hs) & (wo >= pad_l) & (wo < pad_l + Ws)

        val = tl.load(Xp + xo, mask=inb, other=0.0)
        val = _bf16_round(val)  # match torch bf16 input value (sign uses this)
        val = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        val = _bf16_round(val)  # round result back to bf16 like torch
        tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = tuple(value)

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.value
        B, C, Hs, Ws = x.shape
        Ho = Hs + pad_t + pad_b
        Wo = Ws + pad_l + pad_r
        x = x.contiguous()
        out = torch.empty((B, C, Ho, Wo), dtype=x.dtype, device=x.device)
        total = B * C * Ho * Wo
        BLOCK_SIZE = 256
        NPROG = 256
        _pad_sign_kernel[(NPROG,)](
            x, out,
            B, C, Ho, Wo,
            Hs, Ws,
            pad_l, pad_r, pad_t, pad_b,
            NPROG, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
