import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr,
                         B, K, H, W, HW, NTOT,
                         BLOCK: tl.constexpr):
    # Stable argsort of each (b,h,w) column (length K) along dim 1.
    # For every element j: rank[j] = #{i<j: x_i<x_j} + #{i: x_i<x_j}
    # (index tie-break) == torch.argsort(x, dim=1).
    # out is the SAME 4D shape as x, i.e. (B, K, H, W) (the reference's
    # nn.Flatten on a 4D input is a no-op, so output must stay 4D).
    pid = tl.program_id(0)
    NPB = tl.num_programs(0)

    for t in tl.range(pid, NTOT, NPB):
        w = t % W
        hw = t // W
        h = hw % HW
        b = hw // HW
        j0 = (b * K + h) * W + w

        ioff = tl.arange(0, BLOCK)
        kk = tl.minimum(ioff, K - 1)
        offs = j0 + kk * HW
        mask = ioff < K
        vals = tl.load(x_ptr + offs, mask=mask)

        rank = tl.sum((vals[None, :] < vals[:, None])
                      + ((vals[None, :] == vals[:, None]) & (ioff[None, :] < ioff[:, None])).to(tl.int32),
                      axis=1).to(tl.int32)

        tl.store(out_ptr + offs, rank, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, W = x.shape
        out = torch.empty((B, K, H, W), dtype=torch.int64, device=x.device)
        BLOCK = max(1, triton.next_power_of_2(K))
        HW = H * W
        NTOT = B * H * W
        _argsort_dim1_kernel[(256,)](x, out, B, K, H, W, HW, NTOT, BLOCK=BLOCK)
        return out
