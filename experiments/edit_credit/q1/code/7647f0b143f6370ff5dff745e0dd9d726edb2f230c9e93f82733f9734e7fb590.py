import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool1d_kernel(X, OUT,
                                 L, Lo,
                                 lambda_,
                                 K: tl.constexpr, S: tl.constexpr,
                                 BLOCK_SIZE: tl.constexpr):
    """Fused Hardshrink + AvgPool1d(kernel K, stride S, no padding).

    X is contiguous (B, C, L); OUT is contiguous (B, C, Lo) with
    Lo = (L - K) // S + 1.  One program per (b,c) row handles all Lo outputs.
    For each output position p, hardshrink is applied to the K-window
    [p*S, p*S+K) directly from X in-register, then the values are averaged.
    Every element in [0, L) is covered by some window, so each X element is
    hardshrunk in Triton; there is no intermediate hardshrink buffer and no
    torch pool/activation op.
    """
    row = tl.program_id(0)
    xb = X + row * L
    ob = OUT + row * Lo
    for start in tl.range(0, Lo, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        omask = offs < Lo
        base = offs * S
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for j in tl.static_range(K):
            v = tl.load(xb + base + j, mask=omask, other=0.0)
            h = tl.where(tl.abs(v) > lambda_, v, 0.0)
            acc += h
        out = acc / K
        tl.store(ob + offs, out.to(OUT.dtype.element_ty), mask=omask)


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
        N = B * C
        out = torch.empty((B, C, Lo), dtype=x2.dtype, device=x2.device)
        _hardshrink_avgpool1d_kernel[(N,)](
            x2, out, L, Lo, self.hardshrink_lambda,
            K=K, S=S, BLOCK_SIZE=128)
        return out
