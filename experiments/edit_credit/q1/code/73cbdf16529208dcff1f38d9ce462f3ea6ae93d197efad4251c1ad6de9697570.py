import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    # Pass 1: compute max of clamped row values.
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

    # Pass 2: compute logsumexp of clamped row values.
    lse = tl.full((), 0.0, dtype=tl.float32)
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        lse = lse + tl.sum(tl.exp(vals - x_max), 0)
        offs += BLOCK_SIZE
    log_lse = x_max + tl.log(lse)

    # Pass 3: write clamped_log_softmax = clamp(x) - log_lse.
    offs = 0
    while offs < N:
        cols = offs + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, 1.0)
        res = vals - log_lse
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
        BLOCK_SIZE = 1024
        _clamp_log_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
