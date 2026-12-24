import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, B, W, H, p, BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    # out[b, w] = || triu( x[b, :, :], diagonal=0 ) ||_p  reduced over the last
    # dim H  (matches torch.triu(x, 0) then torch.norm(..., p=p, dim=2)).
    # For p == 2 this is the Frobenius norm of the upper-triangular block:
    #   out[b, w] = sqrt( sum_{h=0..w} x[b, w, h]^2 ).
    row = tl.program_id(0)          # row = b * W + w
    b = row // W
    w = row - b * W
    base = X + (b * W + w) * H

    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)
    widx = offs_w[None, :]
    hidx = offs_h[:, None]
    # x[b, w', h] lives at base + (w' - w) * H + h  (base already includes w*H)
    ptrs = base + (widx - w) * H + hidx
    # upper-triangular (diagonal=0): keep elements where w' >= h
    mask = (widx < W) & (hidx < H) & (widx >= hidx)
    x = tl.load(ptrs, mask=mask, other=0.0)

    if p == 2:
        val = tl.sqrt(tl.sum(x * x))
    else:
        ax = tl.maximum(tl.abs(x), 1e-30)
        val = tl.exp((1.0 / p) * tl.log(tl.sum(tl.exp(p * tl.log(ax)))))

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
