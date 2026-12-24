import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _silu_cat_kernel(X1, X2, Out, N1, N2, BLOCK: tl.constexpr):
    # X1: [B, C1, H, W], X2: [B, C2, H, W]
    # Out: [B, C1+C2, H, W]
    # Layout: for each batch b, first C1 channels from silu(X1), then C2 from silu(X2)
    # Total spatial size per channel = H*W = S
    # We treat the tensor as [B, C, S]. Out[b, c, s]:
    #   if c < C1: silu(X1[b, c, s])
    #   else: silu(X2[b, c - C1, s])
    # Flatten: index = b * (C*S) + c * S + s
    # We'll compute per-element.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N1 + N2  # total elements
    mask = offs < total
    # Decompose flat index into (b, c, s)
    # N1 = B * C1 * S, N2 = B * C2 * S
    # We need C1, C2, S, B. Pass them.
    # Actually let's pass S (H*W), C1, C2, B.
    # Recompute: we'll pass these as scalars.
    # For now, use a simpler approach: two separate stores.
    pass


@triton.jit
def _silu_cat_kernel_v2(X1, X2, Out, B, C1, C2, S, BLOCK: tl.constexpr):
    # X1: [B, C1, S], X2: [B, C2, S], Out: [B, C1+C2, S]
    # Total elements = B * (C1 + C2) * S
    # For flat index i in [0, B*(C1+C2)*S):
    #   b = i // ((C1+C2)*S)
    #   rem = i % ((C1+C2)*S)
    #   c = rem // S
    #   s = rem % S
    #   if c < C1: out = silu(X1[b, c, s])
    #   else: out = silu(X2[b, c - C1, s])
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = B * (C1 + C2) * S
    mask = offs < total
    cs = C1 + C2
    b = offs // (cs * S)
    rem = offs % (cs * S)
    c = rem // S
    s = rem % S
    # Load from X1 or X2
    x1_idx = b * (C1 * S) + c * S + s
    x2_idx = b * (C2 * S) + (c - C1) * S + s
    is_x1 = c < C1
    x1_val = tl.load(X1 + x1_idx, mask=mask & is_x1, other=0.0)
    x2_val = tl.load(X2 + x2_idx, mask=mask & (~is_x1), other=0.0)
    x = tl.where(is_x1, x1_val, x2_val)
    y = x * tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, mid_channels):
        super().__init__()

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        S = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        total = B * (C1 + C2) * S
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _silu_cat_kernel_v2[grid](x1, x2, out, B, C1, C2, S, BLOCK=BLOCK)
        return out
