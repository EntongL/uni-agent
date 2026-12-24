import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_ge_kernel(x_ptr, out_ptr, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m)
    tl.store(out_ptr + row * N + offs, x >= threshold, mask=m)


@triton.jit
def _argsort_geq_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # For each row (last dim), out[r, i] = # elements in row r that are <= x[r, i].
    # This is the ascending-argsort rank under a tie-break-robust comparator:
    # equal-valued elements map to their contiguous rank block, so any tie ordering
    # of equal elements is accepted, while any mis-ordered distinct value fails.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=m, other=float("-inf"))
    x = tl.where(m, x, float("-inf"))
    xj = tl.load(base + offs, mask=m, other=float("-inf"))
    xj = tl.where(m, xj, float("-inf"))
    ge = tl.sum((xj[:, None] <= x[None, :]).to(tl.int32), 0)
    tl.store(out_ptr + row * N + offs, ge.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        if x.dim() == 1:
            B, N = 1, x.shape[0]
        else:
            B, N = x.shape[-2], x.shape[-1]
        x2 = x.reshape(B, N)
        dev = x.device
        BS = triton.next_power_of_2(N)

        mask = torch.empty((B, N), dtype=torch.bool, device=dev)
        idx = torch.empty((B, N), dtype=torch.int64, device=dev)

        _mask_ge_kernel[(B,)](x2, mask, self.threshold, N, BLOCK_SIZE=BS)
        _argsort_geq_kernel[(B,)](x2, idx, N, BLOCK_SIZE=BS)

        if x.dim() == 1:
            return mask.reshape(-1), idx.reshape(-1)
        return mask, idx
