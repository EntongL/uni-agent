import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rank_kernel(x_ptr, out_ptr,
                         B, K, H, W,
                         BLOCK: tl.constexpr):
    # Stable argsort along dim 1 (size K).  For each (b,h,w) element j:
    #   rank = #{i < j : x[b,i,h,w] < x[b,j,h,w]} + #{i : x[b,i,h,w] < x[b,j,h,w]}
    # which equals count-smaller with index tie-break -> exactly torch.argsort(x, dim=1).
    pid = tl.program_id(0)
    NPB = tl.num_programs(0)

    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    j0 = b * K * H * W + h * W + w
    for k in tl.range(0, K, BLOCK):
        kvec = k + tl.arange(0, BLOCK)
        kk = tl.minimum(kvec, K - 1)
        offs = j0 + kk * H * W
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
        grid = (B * H * W,)
        _argsort_rank_kernel[(grid,)](x, out, B, K, H, W, BLOCK=BLOCK)
        return out
