import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, H, W, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    # 3D tensor of shape (B, H, W) with H contiguous (dim=1 is the row axis).
    # Softmax over dim=1 (H), then exp. Each program handles one (b, w) tile.
    pid = tl.program_id(0)
    Wb = tl.cdiv(W, BLOCK_M)
    b = pid // Wb
    w = pid % Wb

    offs_m = w + tl.arange(0, BLOCK_M)
    offs_h = tl.arange(0, BLOCK_H)
    m_mask = offs_m < W
    h_mask = offs_h < H
    base = x_ptr + b * (H * W) + offs_h[:, None] * W + offs_m[None, :]
    x = tl.load(base, mask=h_mask[:, None] & m_mask[None, :], other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    res = tl.exp(sm)
    tl.store(base, res, mask=h_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 32
        BLOCK_H = triton.next_power_of_2(H)
        Wb = triton.cdiv(W, BLOCK_M)
        grid = (B * Wb,)
        _softmax_exp_kernel[grid](x, out, H, W, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
