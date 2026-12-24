import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_k_kernel(X, OUT, N, K, HW,
                           K_CONST: tl.constexpr):
    # Softmax is over the K axis (reference F.softmax(x, dim=1)); K is NOT
    # contiguous (stride HW).  One program handles a fixed (n, h, w) spatial
    # location and reduces the tiny K axis with a scalar loop -- no tl.arange,
    # no vector-of-K reduction, no local buffer, so it cannot hit a BiSheng
    # "ub overflow" on large contiguous tiles.
    pid = tl.program_id(0)
    n = pid // HW
    hw = pid % HW

    # --- pass 1: max over K (scalar loop, no vector reduction) ---
    m = float("-inf")
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        m = tl.maximum(m, tv)

    # --- pass 2: sum of exp(t - m) over K (scalar loop) ---
    s = 0.0
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        s += tl.exp(tv - m)

    # --- pass 3: store out = exp(t - m) / s per K ---
    for k in tl.static_range(K_CONST):
        v = tl.load(X + (n * K + k) * HW + hw)
        tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
        o = tl.exp(tv - m) / s
        tl.store(OUT + (n * K + k) * HW + hw, o.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        # Grid over all (n, h, w) locations; K reduced in-register per program.
        _tanh_softmax_k_kernel[(N * HW,)](x, out, N, K, HW, K_CONST=K)
        return out
