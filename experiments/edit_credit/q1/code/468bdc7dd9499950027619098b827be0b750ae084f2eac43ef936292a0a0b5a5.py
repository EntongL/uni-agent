import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fast dense-slab path: each C is contiguous nH*nW; mean over C is a 2D
# elementwise sum of dense slabs (coalesced 256B loads, no unrolled loop).
@triton.jit
def _m2d(Xp, Sp, Op,
         nH, nW, NS,
         BH: tl.constexpr, BW: tl.constexpr, KC: tl.constexpr):
    r = tl.program_id(0)
    c0 = tl.program_id(1)
    s = tl.load(Sp)
    hh = tl.arange(0, BH)
    ww = tl.arange(0, BW)
    base = r * NS + hh[:, None] * nW + ww[None, :]
    acc = tl.zeros((BH, BW), dtype=tl.float32)
    for k in tl.static_range(KC):
        acc += tl.load(Xp + base + (c0 + k) * NS).to(tl.float32)
    acc = acc * (1.0 / tl.cast(KC, tl.float32)) * s
    tl.store(Op + base, acc.to(Op.dtype.element_ty))


# Generic fallback: per row over contiguous W with a static C loop,
# fp32 accumulation; no per-call Python loops / host syncs.
@triton.jit
def _mrow(Xp, Sp, Op,
          nC, nH, nW,
          CMAX: tl.constexpr, BW: tl.constexpr):
    r0 = tl.program_id(0)
    r1 = tl.program_id(1)
    r2 = tl.program_id(2)
    s = tl.load(Sp)
    col = r2 * BW + tl.arange(0, BW)
    m = col < nW
    base = ((r0 * nC + r1) * nH + r2) * nW
    acc = tl.zeros((BW,), dtype=tl.float32)
    for c in tl.static_range(CMAX):
        cc = c < nC
        ptr = Xp + base + c * nH * nW + tl.arange(0, BW)
        v = tl.load(ptr, mask=(cc & m)[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(v, 0)
    acc = acc * (1.0 / tl.cast(nC, tl.float32)) * s
    tl.store(Op + ((r0 * nH + r1) * nW + r2) + tl.arange(0, BW),
             acc.to(Op.dtype.element_ty), mask=m)


def _next_pow2(n):
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


def _pick_block2d(n):
    if n >= 64:
        return 64
    if n >= 32:
        return 32
    if n >= 16:
        return 16
    if n >= 8:
        return 8
    if n >= 4:
        return 4
    if n >= 2:
        return 2
    return 1


def _run_dense(x, scalar, out, nC, nH, nW, NS):
    B = x.shape[0]
    BW = _pick_block2d(nW)
    BH = max(1, (64 * 64) // BW)
    if BH > nH:
        BH = _pick_block2d(nH)
    _m2d[(B * nH, nW // BW)](x, scalar, out, nH, nW, NS,
                             BH=BH, BW=BW, KC=nC)


def _run_generic(x, scalar, out, nC, nH, nW):
    B = x.shape[0]
    BW = 64
    if nW < 64:
        BW = _next_pow2(max(1, nW))
    rows = B * nH
    if nW % BW == 0:
        gw = nW // BW
    else:
        gw = (nW + BW - 1) // BW
    CMAX = _next_pow2(max(1, nC))
    _mrow[(rows, gw)](x, scalar, out, nC, nH, nW,
                      CMAX=CMAX, BW=BW)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = int(num_features)

    def forward(self, x):
        scalar = self.scalar_tensor
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        NS = H * W
        if x.stride(1) == NS and x.stride(2) == W and x.stride(3) == 1 \
                and (W % 16) == 0 and (H % 1) == 0 and (W % _pick_block2d(W)) == 0:
            _run_dense(x, scalar, out, C, H, W, NS)
        else:
            _run_generic(x, scalar, out, C, H, W)
        return out
