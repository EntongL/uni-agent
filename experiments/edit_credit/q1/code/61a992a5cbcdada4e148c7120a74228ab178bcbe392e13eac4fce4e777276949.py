import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(X, OUT,
                     B, C, H, W, W2,
                     BLOCK_C: tl.constexpr,
                     BLOCK_W2: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    c = tl.arange(0, BLOCK_C)
    w = pid_w * BLOCK_W2 + tl.arange(0, BLOCK_W2)

    # x[b, c, h, w] offset: b*C*H*W + c*H*W + h*W + w
    # For a fixed (b, h), tile over (c, w2):
    #   x1 = x[b, c, h, w]
    #   x2 = x[b, c, h, w + W2]
    base = pid_b * C * H * W + pid_h * W
    off1 = base + c[:, None] * (H * W) + w[None, :]
    off2 = off1 + W2

    x1 = tl.load(X + off1)
    x2 = tl.load(X + off2)

    prod = x1 * tl.sigmoid(x2)  # [BLOCK_C, BLOCK_W2]

    # amax over channels (dim=1) -> reduce over c (axis 0)
    m = tl.max(prod, axis=0)  # [BLOCK_W2]

    # out[b, h, w2] offset: b*H*W2 + h*W2 + w2
    out_off = pid_b * H * W2 + pid_h * W2 + w
    tl.store(OUT + out_off, m)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        W2 = W // 2
        out = torch.empty((B, H, W2), device=x.device, dtype=x.dtype)

        BLOCK_C = _next_pow2(C)
        BLOCK_W2 = _next_pow2(W2)

        grid = (B, H, W2 // BLOCK_W2)
        _glu_amax_kernel[grid](x, out, B, C, H, W, W2,
                               BLOCK_C=BLOCK_C,
                               BLOCK_W2=BLOCK_W2)
        return out
