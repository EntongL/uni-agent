import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, W, H, p, BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * W * H

    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)
    widx = offs_w[None, :]
    hidx = offs_h[:, None]
    # row-major: X[row, w, h] -> base + w*H + h
    ptrs = base + widx * H + hidx
    # upper-triangular (diagonal=0): keep elements where w >= h
    mask = (widx < W) & (hidx < H) & (widx >= hidx)
    x = tl.load(ptrs, mask=mask, other=0.0)

    if p == 2:
        val = tl.sum(x * x)
        val = tl.sqrt(val)
    else:
        ax = tl.abs(x)
        val = tl.sum(tl.power(ax, p))
        val = tl.power(val, 1.0 / p)

    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        W = x.size(-2)
        H = x.size(-1)
        out = torch.empty(x.shape[:-2], dtype=x.dtype, device=x.device)
        grid = (x.numel() // (W * H),)
        _triu_norm_kernel[grid](x, out, W, H, self.norm_p,
                                BLOCK_W=triton.next_power_of_2(W),
                                BLOCK_H=triton.next_power_of_2(H))
        return out
