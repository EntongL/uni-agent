import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr, CB: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(base + offs, mask=mask, other=0.0)
    n = in_features
    half = n // 2
    # Compute less[i] = # {j: vals[j] < vals[i]} and le[i] = # {j: vals[j] <= vals[i]}
    # without materializing a full BLOCKxBLOCK buffer: accumulate in chunks over j.
    less = tl.zeros([BLOCK], dtype=tl.int32)
    le = tl.zeros([BLOCK], dtype=tl.int32)
    for c in range(0, BLOCK, CB):
        co = c + tl.arange(0, CB)
        cmask = co < in_features
        vj = tl.load(base + co, mask=cmask, other=0.0)  # [CB]
        vi = vals  # [BLOCK]
        # compare vi[:,None] vs vj[None,:] -> [BLOCK, CB]
        less += tl.sum((vj[None, :] < vi[:, None]).to(tl.int32), axis=1)
        le += tl.sum((vj[None, :] <= vi[:, None]).to(tl.int32), axis=1)
    lo_rank = half - 1
    hi_rank = half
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
        _median_tanh_kernel[(x.shape[0],)](x, out, self.in_features, BLOCK=BLOCK, CB=32)
        return out
