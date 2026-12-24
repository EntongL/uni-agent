import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_kernel(X, HS,
                       N, L,
                       lambda_,
                       BLOCK_SIZE: tl.constexpr):
    """Hardshrink elementwise: x if |x| > lambda else 0.

    X, HS are contiguous (B, C, L) == (N, L).  Each program handles one (b,c)
    row of length L, looping over BLOCK_SIZE chunks.  X/HS stay on-device so
    hardshrink runs in Triton (not pure torch).
    """
    row = tl.program_id(0)
    base = row * L
    for start in tl.range(0, L, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < L
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        v = tl.where(tl.abs(x) > lambda_, x, 0.0)
        tl.store(HS + base + offs, v, mask=mask)


@triton.jit
def _avgpool1d_kernel(HS, OUT,
                      L, Lo,
                      K, S,
                      BLOCK_SIZE: tl.constexpr):
    """Average pool 1D with kernel K, stride S, no padding.

    HS is contiguous (B, C, L); OUT is contiguous (B, C, Lo) with
    Lo = (L - K) // S + 1.  Each program handles one (b,c) row of Lo outputs;
    for each output position p the K-window [p*S, p*S+K) is read directly from
    HS (no zero-padded buffer needed) and averaged.
    """
    row = tl.program_id(0)
    hs = HS + row * L
    out_base = OUT + row * Lo
    for start in tl.range(0, Lo, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        omask = offs < Lo
        pos = offs * S
        acc = tl.zeros((BLOCK_SIZE,), dtype=HS.dtype.element_ty)
        for j in tl.static_range(K):
            s = pos + j
            m = omask & (s < L)
            v = tl.load(hs + s, mask=m, other=0.0)
            acc += v
        out = acc / K
        tl.store(out_base + offs, out, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x2 = x.contiguous()
        B, C, L = x2.shape
        K = self.kernel_size
        S = self.stride
        Lo = (L - K) // S + 1
        out_shape = (B, C, Lo)
        device = x2.device
        N = B * C
        hs = torch.empty_like(x2)
        out = torch.empty(out_shape, dtype=x2.dtype, device=device)
        HS_BLOCK = 256
        POOL_BLOCK = 64
        _hardshrink_kernel[(N,)](x2, hs, N, L, self.hardshrink_lambda,
                                 BLOCK_SIZE=HS_BLOCK)
        _avgpool1d_kernel[(N,)](hs, out, L, Lo, K, S,
                                BLOCK_SIZE=POOL_BLOCK)
        return out
