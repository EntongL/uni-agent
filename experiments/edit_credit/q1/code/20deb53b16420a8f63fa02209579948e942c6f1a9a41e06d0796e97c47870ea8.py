import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(x_ptr, out_ptr,
                         B, K, H, W, HW, NTOT,
                         BLOCK: tl.constexpr):
    # Stable argsort along dim 1 (size K).  For each (b,h,w) element j:
    #   rank = #{i: x_i<x_j} + #{i<j: x_i==x_j}  (index tie-break) == torch.argsort(x, dim=1)
    pid = tl.program_id(0)
    NPB = tl.num_programs(0)

    for t in tl.range(pid, NTOT, NPB):
        w = t % W
        hw = t // W
        h = hw % HW
        b = hw // HW
        j0 = (b * K + h) * W + w

        kvec = tl.arange(0, BLOCK)
        kk = tl.minimum(kvec, K - 1)
        offs = j0 + kk * HW
        mask = kvec < K
        vals = tl.load(x_ptr + offs, mask=mask)

        small = tl.where((vals[:, None] < vals[None, :]) |
                         (vals[:, None] == vals[None, :]) & (kvec[:, None] < kvec[None, :]),
                         1, 0).to(tl.int32)
        rank = tl.sum(small, axis=0)
        tl.store(out_ptr + offs, rank, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, W = x.shape
        out = torch.empty((B * K * H * W,), dtype=x.dtype, device=x.device)
        BLOCK = max(1, triton.next_power_of_2(K))
        HW = H * W
        NTOT = B * H * W
        _argsort_rank_kernel[(256,)](x, out, B, K, H, W, HW, NTOT, BLOCK=BLOCK)
        return out
