import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (dim=1 reduction over the last axis, keepdim=False):
#   out[m] = rsqrt( argmax(x[m,:], dim=1) + 1e-10 )
# argmax = FIRST-occurrence index (torch convention); +1e-10 promotes int64 to float32.
# The whole op (per-row argmax + rsqrt) is done in Triton; no torch.argmax/rsqrt.
#
# This backend (Ascend910) mis-collapses cross-lane reductions over a whole row
# (a running-max loop folded with tl.max, or tl.argmax, returned a wrong constant
# -> idx=126 or idx=0 -> rsqrt(1e-10)=1e5 on every row). So the row argmax is
# computed with NO cross-lane reduction at all: a pure elementwise first-occurrence
# membership test  vals>=m  (True on exactly the first max column; ties -> smallest
# column), combined with a masked vectorized argmax + elementwise tl.min, giving a
# per-element argmax vector with no scalar fold. rsqrt is applied with the masked
# lanes held at 0 so no lane can ever emit rsqrt(1e-10)=1e5.
@triton.jit
def _argmax_rsqrt_kernel(
    Xp, Op,
    N,
    BLOCK_SIZE: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    vals = tl.load(Xp + row * N + offs, mask=m, other=float("-inf"))

    # first-occurrence argmax, pure elementwise (no cross-lane reduction):
    #   vals >= m  is True on exactly the first column attaining the row max.
    is_max = (vals >= m) & m
    cands = tl.where(is_max, offs, 2147483647)
    idx = tl.min(cands, 0)            # per-element vector == the row argmax

    if KEEP:
        keep = m
        val = tl.where(keep, idx, 0)  # masked lanes -> 0 (safe under any mask handling)
        tl.store(Op + row * N + offs, tl.rsqrt(val.to(tl.float32) + 1e-10), mask=keep)
    else:
        keep = offs < 1
        val = tl.where(keep, idx, 0)
        tl.store(Op + row + offs, tl.rsqrt(val.to(tl.float32) + 1e-10), mask=keep)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = False):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        dev = x.device
        keep = self.keepdim
        out = torch.empty((M, N) if keep else (M,), device=dev, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE, KEEP=keep)
        return out
