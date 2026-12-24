import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_k_kernel(X, OUT, N, K, HW, HW_BLOCKS,
                           K_CONST: tl.constexpr, BLOCK: tl.constexpr):
    # Reference = softmax over the K axis (dim=1); K is strided (stride HW).
    # NPU invariant: each program covers <= 65535 contiguous elements and the
    # launch grid coreDim must be <= 65535.  We use a 1-D grid of
    # N*HW_BLOCKS (coreDim = HW_BLOCKS = 2) and, inside, index each element
    # SCALAR-ly (hw = blk*BLOCK + i, no tl.arange, no vector-of-K reduction,
    # no tl.sum/tl.max reduction -> avoids the BiSheng "ub overflow").
    # The tiny K axis is reduced with a scalar tl.static_range loop.
    pid = tl.program_id(0)
    n = pid // HW_BLOCKS
    blk = pid % HW_BLOCKS

    for i in tl.static_range(BLOCK):
        hw = blk * BLOCK + i
        if hw < HW:
            # scalar softmax over K for this (n, hw)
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
        BLOCK = 32768  # contiguous elements per program (<= 65535 NPU limit)
        HW_BLOCKS = (HW + BLOCK - 1) // BLOCK  # coreDim (1-D) = HW_BLOCKS <= 65535
        _tanh_softmax_k_kernel[(N * HW_BLOCKS,)](
            x, out, N, K, HW, HW_BLOCKS, K_CONST=K, BLOCK=BLOCK,
        )
        return out
