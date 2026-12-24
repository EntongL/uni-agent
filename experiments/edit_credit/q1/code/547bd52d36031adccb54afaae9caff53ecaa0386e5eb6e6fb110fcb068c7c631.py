import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_layernorm_kernel(X, W, BIAS, OUT,
                           S, H, eps, BLK_H: tl.constexpr):
    row_id = tl.program_id(0)   # over B*S flattened rows
    b = row_id // S
    s = row_id % S

    offs_h = tl.arange(0, BLK_H)
    base = (b * S + s) * H
    mask_h_full = offs_h < H
    mask_keep = (offs_h <= s) & mask_h_full   # tril on (S,H): keep where col h <= row s

    x = tl.load(X + base + offs_h, mask=mask_h_full, other=0.)
    y = tl.where(mask_keep, x, 0.)

    mean = tl.sum(y, 0) / H
    dy = y - mean
    var = tl.sum(dy * dy, 0) / H
    rstd = 1. / tl.sqrt(var + eps)

    w = tl.load(W + offs_h, mask=mask_h_full, other=0.)
    bv = tl.load(BIAS + offs_h, mask=mask_h_full, other=0.)
    out = dy * rstd * w + bv

    tl.store(OUT + base + offs_h, out, mask=mask_h_full)


class ModelNew(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.hidden_size = hidden_size
        self.ln_weight = nn.Parameter(torch.randn(hidden_size))
        self.ln_bias = nn.Parameter(torch.randn(hidden_size))
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        Bz, S, H = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _tril_layernorm_kernel[(Bz * S,)](
            x, self.ln_weight, self.ln_bias, out,
            S, H, self.eps, BLOCK_H,
        )
        return out
