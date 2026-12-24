import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_maxsum_kernel(x_ptr, maxsum_ptr, numel, NCHUNK, BLOCK_SIZE: tl.constexpr):
    # Chunked pass 1: each program reduces one [chunk] slice of the flattened
    # tensor, then atomically merges its local max and sum-of-exp into maxsum_ptr.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    start = pid * BLOCK_SIZE
    mask = (start + offs) < numel
    x = tl.load(x_ptr + start + offs, mask=mask, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    tl.atomic_max(maxsum_ptr + 0, m)
    tl.atomic_add(maxsum_ptr + 1, s)


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, maxsum_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Chunked pass 2: each program maps its slice back to probabilities using the
    # globally reduced max/sum, computes cos, and stores.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    start = pid * BLOCK_SIZE
    mask = (start + offs) < numel
    x = tl.load(x_ptr + start + offs, mask=mask, other=float("-inf")).to(tl.float32)
    m = tl.load(maxsum_ptr + 0)
    s = tl.load(maxsum_ptr + 1)
    p = tl.exp(x - m) / s
    tl.store(out_ptr + start + offs, tl.cos(p), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        NCHUNK = triton.cdiv(numel, BLOCK)
        maxsum = torch.zeros(2, dtype=torch.float32, device=x.device)
        _reduce_maxsum_kernel[(NCHUNK,)](x, maxsum, numel, NCHUNK, BLOCK_SIZE=BLOCK)
        _softmax_cos_kernel[(NCHUNK,)](x, out, maxsum, numel, BLOCK_SIZE=BLOCK)
        return out
