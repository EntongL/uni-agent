import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, Out, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * (C * H * W)
    h = tl.arange(0, H)
    w = tl.arange(0, W)
    best_val = float("-inf")
    best_idx = 2**31 - 1
    for c in tl.static_range(C):
        x = tl.load(x_base + c * (H * W) + h[:, None] * W + w[None, :]).to(tl.float32)
        silu = x * tl.sigmoid(x)
        flat_idx = c * (H * W) + h[:, None] * W + w[None, :]
        tmax = tl.max(silu, axis=None)
        if tmax > best_val:
            best_val = tmax
            best_idx = tl.min(tl.where(silu == best_val, flat_idx, 2**31 - 1), axis=None)
    tl.store(Out + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        grid = (B,)
        _silu_argmax_kernel[grid](x, out, C, H, W)
        return out
