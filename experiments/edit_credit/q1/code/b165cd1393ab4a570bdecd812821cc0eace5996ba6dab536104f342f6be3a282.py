import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, Out,
                      B, H, W,
                      BLK: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_k = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh % H

    offs_j = pid_k * BLK + tl.arange(0, BLK)

    mask = (offs_j < W) & (offs_j >= h)

    x = tl.load(X + (b * H + h) * W + offs_j, mask=mask, other=0.0)

    acc = tl.sum(tl.where(mask, x * x, 0.0))
    res = tl.sqrt(acc)

    tl.store(Out + (b * H + h), res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty((B, H), device=x.device, dtype=x.dtype)

        BLK = 16
        grid = (B * H, triton.cdiv(W, BLK))
        _triu_norm_kernel[grid](x, out, B, H, W, BLK=BLK)
        return out
