import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT,
                      M, N, K,
                      BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // N
    n = pid % N

    acc = tl.full((), 1.0, dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        ptrs = X + (m * N + n) * K + ks
        x = tl.load(ptrs)
        t = x + tl.sigmoid(x)
        v = x * t
        acc = acc * tl.sum(v, axis=0)

    optr = OUT + m * N + n
    tl.store(optr, acc)


def _mish_prod(x):
    # x shape: (B, C, H, W); prod over dim=2 (H) -> (B, C, W)
    B, C, H, W = x.shape
    out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)
    grid = (B * C * W,)
    _mish_prod_kernel[grid](x, out, C, W, H, BLOCK_K=32)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _mish_prod(x)
