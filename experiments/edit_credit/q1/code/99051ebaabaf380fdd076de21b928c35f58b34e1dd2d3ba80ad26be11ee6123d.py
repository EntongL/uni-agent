import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(base + offs, mask=mask, other=0.0)
    n = in_features
    half = n // 2
    # M[i, j] = vals[j] < vals[i]  -> less[i] = number of elements strictly less than vals[i]
    # Mle[i, j] = vals[j] <= vals[i] -> le[i] = number of elements less than or equal to vals[i]
    vi = tl.broadcast_to(vals[:, None], (BLOCK, BLOCK))  # vi[i,j] = vals[i]
    vj = tl.broadcast_to(vals[None, :], (BLOCK, BLOCK))  # vj[i,j] = vals[j]
    less = tl.sum((vj < vi).to(tl.int32), axis=1)   # less[i] = # {j: vals[j] < vals[i]}
    le = tl.sum((vj <= vi).to(tl.int32), axis=1)    # le[i] = # {j: vals[j] <= vals[i]}
    lo_rank = half - 1  # 0-indexed rank of lower middle
    hi_rank = half      # 0-indexed rank of upper middle
    lo_sel = (less <= lo_rank) & (lo_rank < le)
    hi_sel = (less <= hi_rank) & (hi_rank < le)
    lo_val = tl.max(tl.where(lo_sel, vals, float('-inf')))
    hi_val = tl.max(tl.where(hi_sel, vals, float('-inf')))
    median = (lo_val + hi_val) / 2.0
    result = tl.math.tanh(median)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(self.in_features)
        _median_tanh_kernel[(x.shape[0],)](x, out, self.in_features, BLOCK=BLOCK)
        return out
