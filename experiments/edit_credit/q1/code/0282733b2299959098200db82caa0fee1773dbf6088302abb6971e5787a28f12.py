import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x_ptr, y_ptr, out_ptr, R, C, S, BLOCK_C: tl.constexpr):
    # x, y: [R, C, S]; reduce over dim=1 (C). out: [R, S]
    r = tl.program_id(0)
    s = tl.program_id(1)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = r * C * S + s
    x = tl.load(x_ptr + base + offs * S, mask=mask, other=0.0)
    y = tl.load(y_ptr + base + offs * S, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    cos_sim = dot / (nx * ny)
    tl.store(out_ptr + r * S + s, cos_sim)


@triton.jit
def _log_softmax_kernel(in_ptr, out_ptr, R, S, BLOCK_R: tl.constexpr):
    # in, out: [R, S]; log_softmax over dim=0 (R), per column s
    s = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    vals = tl.load(in_ptr + offs * S + s, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    exp = tl.exp(vals - max_val)
    sum_exp = tl.sum(exp)
    result = tl.log(exp / sum_exp)
    tl.store(out_ptr + offs * S + s, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = x.shape
        if x.dim() == 3:
            R, C, S = shape[0], shape[1], shape[2]
        else:
            R, C, S = shape[0], 1, shape[1]
        cos_sim = torch.empty((R, S), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _cosine_kernel[(R, S)](x, y, cos_sim, R, C, S, BLOCK_C=BLOCK_C)
        out = torch.empty((R, S), dtype=x.dtype, device=x.device)
        BLOCK_R = triton.next_power_of_2(R)
        _log_softmax_kernel[(S,)](cos_sim, out, R, S, BLOCK_R=BLOCK_R)
        return out
