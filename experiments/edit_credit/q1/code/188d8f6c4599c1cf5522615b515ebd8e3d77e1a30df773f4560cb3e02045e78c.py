import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, H, W, BLOCK_H: tl.constexpr):
    # X: [B, H, W] contiguous. Softmax along dim=1 (height), then elementwise exp.
    # Each program handles one (batch, width) column vector of length H.
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    base = pid_b * H * W + pid_w
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H

    x = tl.load(X + base + offs_h * W, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = e / s
    out = tl.exp(p)
    tl.store(Y + base + offs_h * W, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _softmax_exp_kernel[(B, W)](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
