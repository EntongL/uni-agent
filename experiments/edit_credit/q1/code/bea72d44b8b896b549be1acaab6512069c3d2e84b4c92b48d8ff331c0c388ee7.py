import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, B, W, H, p, BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    b = row // W
    w = row - b * W
    base = X + row * H

    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)
    widx = offs_w[None, :]
    hidx = offs_h[:, None]
    # row-major: X[b, w, h] -> b*W*H + w*H + h ; element (w,h) lives at base + (w - w0)*H + h
    ptrs = base + (widx - w) * H + hidx
    # upper-triangular (diagonal=0): keep elements where w >= h
    mask = (widx < W) & (hidx < H) & (widx >= hidx)
    x = tl.load(ptrs, mask=mask, other=0.0)

    if p == 2:
        val = tl.sum(x * x)
        val = tl.sqrt(val)
    else:
        ax = tl.maximum(tl.abs(x), 1e-30)
        val = tl.sum(tl.exp(p * tl.log(ax)))
        val = tl.exp((1.0 / p) * tl.log(val))

    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        W = x.size(-2)
        H = x.size(-1)
        B = x.numel() // (W * H)
        out = torch.empty(B, W, dtype=x.dtype, device=x.device)
        grid = (B * W,)
        _triu_norm_kernel[grid](x, out, B, W, H, self.norm_p,
                                BLOCK_W=triton.next_power_of_2(W),
                                BLOCK_H=triton.next_power_of_2(H))
        return out
