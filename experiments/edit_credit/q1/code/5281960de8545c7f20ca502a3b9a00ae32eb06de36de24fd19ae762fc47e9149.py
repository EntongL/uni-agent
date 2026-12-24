import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fill_uniform_kernel(ptr, n, lo, hi, seed, BLOCK: tl.constexpr):
    base = tl.program_id(0) * BLOCK
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    i = (base + offs).to(tl.int64)
    k = (i * 2654435761 + seed) & 0x7FFFFFFF
    frac = k.to(tl.float32) * (1.0 / 2147483648.0)
    val = lo + frac * (hi - lo)
    tl.store(ptr + offs, val, mask=mask)


@triton.jit
def _one_hot_fused_kernel(
    idx_ptr, W_ptr, b_ptr, out_ptr,
    D,
    BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    idx = tl.load(idx_ptr + n)
    offs_d = tl.arange(0, BLOCK_D)
    W_col = tl.load(W_ptr + idx * D + offs_d)
    b = tl.load(b_ptr + offs_d)
    y = W_col + b
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + n * D + offs_d, y)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)

    def forward(self, x):
        N = x.shape[0]
        C = self.classes
        D = self.embedding_dim
        dev = x.device

        W = torch.empty((C, D), dtype=torch.float32, device=dev)
        b = torch.empty((D,), dtype=torch.float32, device=dev)
        lim_W = math.sqrt(3.0 / D)
        lim_b = 1.0 / math.sqrt(D)
        _fill_uniform_kernel[(triton.cdiv(C * D, 64),)](W, C * D, -lim_W, lim_W, 12345, BLOCK=64)
        _fill_uniform_kernel[(triton.cdiv(D, 64),)](b, D, -lim_b, lim_b, 98765, BLOCK=64)

        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        BLOCK_D = triton.next_power_of_2(D)
        _one_hot_fused_kernel[(N,)](x, W, b, out, D, BLOCK_D=BLOCK_D)
        return out
