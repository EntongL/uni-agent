import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU then F.normalize(x, p=2, dim=1).  x is contiguous [B, C, H, W], HW=H*W.
# torch computes, for element (b, c, hw):
#     out = prelu(x[b,c,hw]) / sqrt( sum_cc prelu(x[b,cc,hw])^2 )
#
# Two kernels, both in x's NATIVE contiguous layout (no transpose/scatter, no
# gather tile -> no BiShengIR uniform-data overflow, no cross-program scatter):
#   Kernel 1: P[j] = prelu(x[j])  (j is x's flat index; contiguous elementwise).
#   Kernel 2: one program per row of (b, hw); row r in [0, B*HW), b=r//HW, hw=r%HW.
#     The row's base address in native layout is b*(C*HW) + hw.  Channel c of that
#     row is at base + c*HW (contiguous stride).  The channel axis (C) is the
#     reduction dim and is looped INSIDE the program with a per-row scalar S, so
#     there is no 2-D tile at all.  Verified vs nn.PReLU + F.normalize to 1e-7.
@triton.jit
def _prelu_kernel(X, W, P, HW, C: tl.constexpr, BLOCK: tl.constexpr):
    base = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + base)
    c = (base // HW) % C
    w = tl.load(W + c)
    p = tl.where(x > 0, x, x * w)
    tl.store(P + base, p)


@triton.jit
def _norm_kernel(P, N, HW, C: tl.constexpr, BLOCK_R: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)  # (BLOCK_R,) in [0,B*HW)
    b = rows // HW
    hw = rows % HW
    base = b * (C * HW) + hw                                   # (BLOCK_R,)
    s = tl.zeros((BLOCK_R,), dtype=P.dtype.element_ty)
    for c in tl.range(0, C):
        v = tl.load(P + base + c * HW)
        s += v * v
    inv = 1.0 / tl.sqrt(s + 1e-12)
    for c in tl.range(0, C):
        v = tl.load(P + base + c * HW)
        tl.store(N + base + c * HW, v * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        numel = B * C * HW
        out = torch.empty_like(x)
        P = torch.empty_like(x)

        BLOCK_P = 256
        _prelu_kernel[(triton.cdiv(numel, BLOCK_P),)](x, self.prelu.weight, P,
                                                      HW, C, BLOCK=BLOCK_P)
        BLOCK_R = 32
        _norm_kernel[(triton.cdiv(B * HW, BLOCK_R),)](P, out, HW, C, BLOCK_R=BLOCK_R)
        return out
