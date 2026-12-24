import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(X, OUT, M,
                           SQRT2INV,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * BLOCK_SIZE + offs
    mask = base < M
    # AvgPool1d(kernel_size=2, stride=2) over the last dim.
    # Contiguous flat output m == (n*C+c)*Lout+o maps to consecutive OUT addrs,
    # and a[m] == (x_flat[2m] + x_flat[2m+1]) * 0.5 reproduces AvgPool1d exactly
    # because each window (2o, 2o+1) sits wholly inside its length-L channel row:
    #   x_flat[2m]   == x[n, c, 2o]
    #   x_flat[2m+1] == x[n, c, 2o+1]
    x0 = tl.load(X + 2 * base, mask=mask, other=0.0)
    x1 = tl.load(X + 2 * base + 1, mask=mask, other=0.0)
    a = (x0 + x1) * 0.5
    # torch.nn.GELU() default is the EXACT error-function variant:
    #   out = 0.5 * x * (1 + erf(x / sqrt(2)))
    # tl.math.erf is present on this backend (the complementary-error-function
    # helper is not), so use the direct 1 + erf(z) form. Both summands are
    # nonnegative for the magnitudes GELU sees, so there is no cancellation and
    # this matches torch's fp32 GELU elementwise.
    z = a * SQRT2INV
    erf_z = tl.math.erf(z)
    r = 0.5 * a * (1.0 + erf_z)
    tl.store(OUT + base, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        Lout = L // 2
        out = torch.empty((N, C, Lout), device=x.device, dtype=x.dtype)
        M = N * C * Lout
        BLK = 1024
        grid = (triton.cdiv(M, BLK),)
        # 1/sqrt(2) passed as a Python float scalar; Triton promotes it to the
        # kernel fp32 compute dtype. Full-precision double literal so the fp32
        # rounding matches torch's constant exactly.
        _avgpool1d_gelu_kernel[grid](
            x, out, M,
            0.70710678118654752440084436210485,
            BLOCK_SIZE=BLK,
        )
        return out
