import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, Out, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * (C * H * W)
    best_val = tl.full((), float("-inf"), tl.float32)
    best_idx = tl.full((), 2**31 - 1, tl.int32)
    for c in tl.static_range(C):
        for h0 in tl.static_range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            w = tl.arange(0, W)
            idx = x_base + c * (H * W) + h[:, None] * W + w[None, :]
            x = tl.load(idx).to(tl.float32)
            silu = x * tl.sigmoid(x)
            flat_idx = c * (H * W) + h[:, None] * W + w[None, :]
            m = silu > best_val
            best_val = tl.maximum(best_val, tl.max(silu, axis=None))
            hit = silu == best_val
            cand = tl.where(hit, flat_idx, 2**31 - 1)
            best_idx = tl.where(m, tl.min(cand, axis=None), best_idx)
    tl.store(Out + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        grid = (B,)
        _silu_argmax_kernel[grid](x, out, C, H, W, BLOCK_H=32)
        return out
