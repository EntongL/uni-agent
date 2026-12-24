import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_k_kernel(X, OUT, N, K, HW,
                           K_CONST: tl.constexpr):
    # Reference = softmax over the K axis (dim=1); K is strided, not contiguous.
    # One program per (n, h, w) spatial location.  coreDim == N*HW (a single
    # 1-D grid) is the launch form this NPU accepts for this kernel; the K
    # reduction is a *scalar* tl.static_range loop (no tl.arange, no
    # vector-of-K reduction, no local buffer), so it cannot hit the BiSheng
    # "ub overflow" that a BLOCK=HW contiguous tile does.
    pid = tl.program_id(0)
    n = pid // HW
    hw = pid % HW

    # Pass A: tanh + max + sum-of-exp over K (scalar loop).
    m = float("-inf")
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K_CONST + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        m = tl.maximum(m, tv)

    s = 0.0
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K_CONST + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        s += tl.exp(tv - m)

    # Pass B: store exp(t - m) / s per K (scalar loop).
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K_CONST + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        o = tl.exp(tv - m) / s
        tl.store(OUT + (n * K_CONST + k) * HW + hw, o.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        # Grid over all (n, h, w) locations; K reduced as a scalar loop.
        _tanh_softmax_k_kernel[(N * HW,)](x, out, N, K, HW, K_CONST=K)
        return out
