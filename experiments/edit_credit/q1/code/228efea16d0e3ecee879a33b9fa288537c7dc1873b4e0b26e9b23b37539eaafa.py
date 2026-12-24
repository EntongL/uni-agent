import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out,
                      K, L,
                      BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_l = tl.program_id(1)
    c = tl.program_id(2)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    ptr = X + (c * K + offs_k[:, None]) * L + offs_l[None, :]
    x = tl.load(ptr)

    # ---- accurate fp32 acos(x) for x in [0,1) using only sqrt/sin/cos ----
    # high branch (x >= 0.5): series in u = 1 - x  (well conditioned, no cancellation)
    u = 1.0 - x
    t = tl.sqrt(2.0 * u)
    p = (1.0 + u / 12.0 + 3.0 * u * u / 160.0
         + 5.0 * u * u * u / 896.0
         + 35.0 * u * u * u * u / 18432.0
         + 63.0 * u * u * u * u * u / 409600.0)
    ser = t * p
    # low branch (x < 0.5): cos-Newton on half-angle, solve cos(phi)=c, acos=2*phi
    cc = tl.sqrt((1.0 + x) / 2.0)
    ss = tl.sqrt((1.0 - x) / 2.0)
    phi = ss
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    phi = phi + (tl.cos(phi) - cc) / tl.maximum(tl.sin(phi), 1e-6)
    nc = 2.0 * phi
    acos_val = tl.where(x >= 0.5, ser, nc)

    out = tl.where(offs_k[:, None] >= offs_l[None, :], acos_val, 0.0)
    tl.store(Out + (c * K + offs_k[:, None]) * L + offs_l[None, :], out)


def _launch(x):
    C, K, L = x.shape
    out = torch.empty_like(x)
    BK, BL = 32, 32
    grid = (triton.cdiv(K, BK), triton.cdiv(L, BL), C)
    _acos_triu_kernel[grid](x, out, K, L, BLOCK_K=BK, BLOCK_L=BL)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        return _launch(x)
