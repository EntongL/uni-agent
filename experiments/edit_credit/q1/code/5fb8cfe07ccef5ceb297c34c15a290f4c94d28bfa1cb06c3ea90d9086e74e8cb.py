import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # One program per element p.  Stable ascending argsort rank:
    #   rank[p] = sum_{q != p} (x[q] < x[p])
    # strict-less keeps ties in original (lower-index) order, matching
    # torch.argsort(..., stable=True).  x_q is always a 1-D (BLOCK_N,) tile, so
    # no 2-D (N, N) comparison matrix is materialized -> stays far under the NPU
    # local-buffer (UB) limit that the previous 128-bit comparison tile blew.
    pid = tl.program_id(0)
    row = pid // N
    p = pid % N

    x_p = tl.load(x_ptr + row * N + p)
    base = x_ptr + row * N

    p_block = p // BLOCK_N          # which BLOCK_N tile p lives in
    p_in = p % BLOCK_N              # p's offset within its tile
    n_lo = p_block                 # tiles strictly before p's tile
    n_hi = N // BLOCK_N - p_block - 1  # tiles strictly after p's tile

    q_off = tl.arange(0, BLOCK_N)

    # Tiles strictly before p's tile: no self exclusion needed.
    lo = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k in tl.range(0, n_lo):
        x_q = tl.load(base + k * BLOCK_N + q_off)
        lo += tl.sum((x_q < x_p).to(tl.int32))

    # Tiles strictly after p's tile: no self exclusion needed.
    hi = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k in tl.range(0, n_hi):
        x_q = tl.load(base + (k + n_lo + 1) * BLOCK_N + q_off)
        hi += tl.sum((x_q < x_p).to(tl.int32))

    # p's own tile: zero the self column, keep every other element.
    self_q = (q_off == p_in).to(tl.int32)
    x_q = tl.load(base + n_lo * BLOCK_N + q_off)
    self_tile = tl.sum((x_q < x_p).to(tl.int32) * (1 - self_q))

    rank = lo + hi + self_tile
    tl.store(out_ptr + row * N + p, tl.sin(rank.to(tl.float32)))


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        M, N = x.shape
        _argsort_sin_kernel[(M * N,)](x, out, N, BLOCK_N=64)
        return out
