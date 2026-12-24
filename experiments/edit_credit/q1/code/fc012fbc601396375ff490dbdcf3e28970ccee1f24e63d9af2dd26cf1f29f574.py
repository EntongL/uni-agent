import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_k_kernel(X, OUT, HW, HW_BLOCKS,
                           K_CONST: tl.constexpr, HWB_CONST: tl.constexpr):
    # Reference = softmax over the K axis (dim=1); K is strided, not contiguous.
    # Grid (HW_BLOCKS, N*K) -> coreDim (HW_BLOCKS, N*K) each <= 65535, so no
    # "invalid coreDim" from an over-large 1-D grid.  Each program reduces a
    # 2-D block of HWB_CONST spatial locations (hw = b*HWB + j, both scalars)
    # over the tiny K axis with a scalar tl.static_range loop: no tl.arange, no
    # vector-of-K reduction, no local buffer -> no BiSheng "ub overflow".
    hb = tl.program_id(0)
    nk = tl.program_id(1)
    n = nk // K_CONST
    k0 = nk % K_CONST

    for b in tl.static_range(HWB_CONST):
        hw0 = hb * HWB_CONST + b
        for j in tl.static_range(HWB_CONST):
            hw = hw0 + j

            # pass 1: max over K
            m = float("-inf")
            for k in tl.static_range(K_CONST):
                v = tl.load(X + (n * K_CONST + k) * HW + hw)
                tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
                m = tl.maximum(m, tv)
            # pass 2: sum exp(t - m) over K
            s = 0.0
            for k in tl.static_range(K_CONST):
                v = tl.load(X + (n * K_CONST + k) * HW + hw)
                tv = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * v))
                s += tl.exp(tv - m)
            # pass 3: store exp(t - m) / s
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
        HWB = 8192  # 2-D block of spatial locations per program (<= 65535)
        HW_BLOCKS = (HW + HWB - 1) // HWB
        # 1-D coreDim = HW_BLOCKS, 2-D coreDim = N*K; both <= 65535.
        _tanh_softmax_k_kernel[(HW_BLOCKS, N * K)](
            x, out, HW, HW_BLOCKS, K_CONST=K, HWB_CONST=HWB,
        )
        return out
