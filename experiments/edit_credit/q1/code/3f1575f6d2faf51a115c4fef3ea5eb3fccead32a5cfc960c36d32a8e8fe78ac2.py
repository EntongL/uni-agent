import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, a_ptr, out_ptr, C, L,
                            BLOCK_L: tl.constexpr):
    # Fused PReLU + per-row L2 normalize.
    #   x : (N, C, H, W) contiguous row-major.  Each (n, c) row is contiguous
    #       of length L = H*W at base offset n*(C*L) + c*L.
    #   a : PReLU gain, one per channel, a_ptr + c.
    #   y = where(x >= 0, x, a_c * x);  out = y / sqrt(sum_c sum_L y^2)
    # The PReLU activation, the per-row sum-of-squares reduction and the
    # normalization all live in Triton (tl.load / tl.store).
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    base = n * (C * L) + c * L

    # PReLU gain for this channel, promoted to fp32 so the reduction accumulates
    # in fp32 even when x is a half precision tensor.
    a = tl.load(a_ptr + c)
    a32 = a.to(tl.float32) + 0.0

    # Pass 1: per-row sum of squares of the PReLU-activated values.
    ssq = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for start in tl.range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        m = offs < L
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        y = tl.where(v >= 0.0, v, a32 * v)
        ssq += tl.where(m, y * y, 0.0)
    norm = tl.rsqrt(tl.sum(ssq) + 1e-12)

    # Pass 2: store the normalized PReLU output.
    for start in tl.range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        m = offs < L
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        y = tl.where(v >= 0.0, v, a32 * v)
        tl.store(out_ptr + base + offs, (y * norm).to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.p = nn.Parameter(torch.full((num_parameters,), float(init), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        L = H * W
        out = torch.empty_like(x)
        BLOCK_L = 256
        _prelu_normalize_kernel[(N * C,)](x, self.p, out, C, L, BLOCK_L=BLOCK_L)
        return out
