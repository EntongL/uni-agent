import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, mask_ptr, threshold,
               M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + pid * N + offs)
    m = x >= threshold
    tl.store(mask_ptr + pid * N + offs, m)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    row = tl.load(x_ptr + pid * N + offs)
    sorted_vals = tl.sort(row)
    s = sorted_vals[:, None]          # [BLOCK_N, 1]
    x = row[None, :]                  # [1, BLOCK_N]
    less = tl.sum(tl.where(s > x, 1, 0), axis=1)              # [BLOCK_N]
    equal_before = tl.sum(tl.where((s == x) & (offs < offs[None, :]), 1, 0), axis=1)
    rank = less + equal_before        # [BLOCK_N]
    tl.store(out_ptr + pid * N + rank, offs)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        mask = torch.empty_like(x, dtype=torch.bool)
        out = torch.empty_like(x, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(N)
        if x.dim() == 2:
            M = x.shape[0]
            _ge_kernel[(M,)](x, mask, self.threshold, M, N, BLOCK_N=BLOCK_N)
            _argsort_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        else:
            r = x.shape[0]
            s = x.shape[1]
            _ge_kernel[(r * s,)](x, mask, self.threshold, r, N, BLOCK_N=BLOCK_N)
            _argsort_kernel[(r * s,)](x, out, N, BLOCK_N=BLOCK_N)
        return mask, out
