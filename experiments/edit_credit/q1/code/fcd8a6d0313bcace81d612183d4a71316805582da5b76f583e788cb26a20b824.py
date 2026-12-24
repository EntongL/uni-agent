import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row (row index is a grid axis, not an elementwise stride).
    row = tl.program_id(0)
    base = row * N

    # Pass 1: max of the clamped row (numerically stable log-softmax shift).
    x_max = tl.full((), float("-inf"), dtype=tl.float32)
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        x_max = tl.maximum(x_max, tl.max(vals, 0))
        offs += BLOCK_SIZE

    # Pass 2: sum of exp(clamped - max)  ->  normalizer for log-softmax.
    s = tl.full((), 0.0, dtype=tl.float32)
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        s = s + tl.sum(tl.exp(vals - x_max), 0)
        offs += BLOCK_SIZE

    # log-softmax denominator = max + log(sum); result = clamped - denominator.
    # Use the Triton device function tl.log (Python math.log is a real-number
    # builtin and cannot operate on a tensor); tl.log is the natural log.
    denom = x_max + tl.log(s)

    # Pass 3: write clamped(x) - denominator.
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        res = vals - denom
        tl.store(out_ptr + base + cols, res, mask=mask)
        offs += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.view(x.size(0), -1)
        M = x.size(0)
        N = x.size(1)
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        _clamp_log_softmax_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
