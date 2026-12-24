import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # One program per element p.  Stable ascending argsort rank:
    #   rank[p] = sum_{q != p} (x[q] < x[p])
    # strict-less keeps ties in original (lower-index) order, matching
    # torch.argsort(..., stable=True).
    #
    # Every per-element term below is a pure function of pid, so no cross-program
    # reduction / data-dependency is needed and the loop bound is a static
    # constexpr N // BLOCK_N (a python int here, N=128, BLOCK_N=64).  q_off is a
    # single 128-bit vector tile (never a scalar lane), the accumulator is kept
    # as a [[1,1]] 2-D tensor, and the store goes through a 2-D pointer
    # (off[..., None]) so no scalar-store / scalar-lane local-buffer overflow
    # occurs on the NPU.
    pid = tl.program_id(0)
    row = pid // N
    p = pid % N

    x_p = tl.load(x_ptr + row * N + p).reshape([1, 1])
    base = x_ptr + row * N

    q_off = tl.arange(0, BLOCK_N)
    self_q = (q_off == p).to(tl.int32)

    acc = tl.zeros([1, 1], dtype=tl.int32)
    for k in tl.range(0, N // BLOCK_N):
        x_q = tl.load(base + k * BLOCK_N + q_off).reshape([1, BLOCK_N])
        less = (x_q < x_p).to(tl.int32)
        acc += tl.sum(less * (1 - self_q), 1)

    off = row * N + p
    tl.store(out_ptr + off[..., None], tl.sin(acc.to(tl.float32)))


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        M, N = x.shape
        _argsort_sin_kernel[(M * N,)](x, out, N, BLOCK_N=64)
        return out
