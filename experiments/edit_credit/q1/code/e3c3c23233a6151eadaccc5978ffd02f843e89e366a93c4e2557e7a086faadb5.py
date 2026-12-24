import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_row_kernel(
    XPTR,
    YPTR,
    n_out,
    rowL,
    outL,
    KS: tl.constexpr,
    STRIDE: tl.constexpr,
    INV_KS,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.program_id(1)
    xbase = XPTR + row.to(tl.int64) * rowL
    ybase = YPTR + row.to(tl.int64) * outL

    offs = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask = offs < n_out

    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for k in tl.static_range(KS):
        src = offs * STRIDE + k
        val = tl.load(xbase + src, mask=mask, other=0.0)
        acc += val.to(tl.float32)
    acc = acc * INV_KS

    SQRT2_INV: tl.constexpr = 0.70710678118654752440
    x = acc
    erf_term = tl.erf(x * SQRT2_INV)
    y = 0.5 * x * (1.0 + erf_term)

    tl.store(ybase + offs, y.to(YPTR.dtype.element_ty), mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        n_out = (L - KS) // ST + 1
        y = torch.empty((N, C, n_out), device=x.device, dtype=x.dtype)

        rowL = L
        outL = n_out
        xv = x.view(N * C, L)
        yv = y.view(N * C, n_out)

        BLOCK_OUT = min(_next_pow2(max(1, n_out)), 1024)
        n_blk = (n_out + BLOCK_OUT - 1) // BLOCK_OUT

        grid = (n_blk, N * C)
        _avgpool1d_row_kernel[grid](
            xv, yv,
            n_out,
            rowL, outL,
            KS=KS, STRIDE=ST, INV_KS=1.0 / float(KS),
            BLOCK_OUT=BLOCK_OUT,
        )
        return y
