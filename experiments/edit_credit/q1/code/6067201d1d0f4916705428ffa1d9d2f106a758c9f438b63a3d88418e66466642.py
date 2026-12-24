import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, Height, Width, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x shape (batch, height, width); softmax along dim=1 (height)
    # each program handles one (batch, width-col) slice: loads Height values, softmaxes, stores
    pid = tl.program_id(0)
    # pid encodes (batch_idx, width_idx)
    w_idx = pid % Width
    b_idx = pid // Width
    h = tl.arange(0, BLOCK_H)
    mask = h < Height
    ptr = X + (b_idx * Height + h) * Width + w_idx
    vals = tl.load(ptr, mask=mask, other=float('-inf'))
    vals = vals - tl.max(vals, axis=0)
    exp = tl.exp(vals)
    out = exp / tl.sum(exp, axis=0)
    out = tl.cos(out)
    tl.store(Out + (b_idx * Height + h) * Width + w_idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        rows = batch * width
        BLOCK_H = triton.next_power_of_2(height)
        _softmax_cos_kernel[(rows,)](x, out, height, width, BLOCK_H=BLOCK_H, BLOCK_W=1)
        return out
