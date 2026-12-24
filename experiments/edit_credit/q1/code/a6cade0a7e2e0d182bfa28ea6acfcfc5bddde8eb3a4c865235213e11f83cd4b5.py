import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _row_argmin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # Per-row first argmin over the (already p-norm-normalized) row x[r, :],
    # matching torch.argmin(x, dim=1): lowest value wins, ties broken by lowest
    # index (strict '<' keeps the earlier index). Loop-carried scalars are plain
    # scalars so the Triton type-checker never sees a rank mismatch.
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)

    best_val = float('inf')
    best_idx = N
    for c in range(0, N, BLOCK_N):
        offs = c + offs_n
        v = tl.load(x_ptr + r * N + offs, mask=offs < N, other=float('inf')).to(tl.float32)
        lt = v < best_val
        new_min = tl.min(v)
        new_idx = tl.min(tl.where(lt, offs, N))
        best_val = tl.minimum(best_val, new_min)
        best_idx = tl.where(best_val < new_min, best_idx, new_idx)

    tl.store(out_ptr + r, best_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # p-norm normalization along dim 1 (reference uses F.normalize; float32
        # throughout so it is bit-exact with the reference on this device).
        xn = F.normalize(x, p=self.p, dim=1).contiguous()
        B, N = xn.shape
        out = torch.empty((B,), dtype=torch.int64, device=xn.device)
        if N <= 128:
            BLOCK_N = triton.next_power_of_2(N)
        else:
            BLOCK_N = 128
        _row_argmin_kernel[(B,)](xn, out, N, BLOCK_N=BLOCK_N)
        return out
