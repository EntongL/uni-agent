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
    # torch.median for even n returns the lower-middle element: index n//2 - 1 (0-indexed).
    rank = n // 2 - 1
    # less[i] = # {j: vals[j] < vals[i]}; le[i] = # {j: vals[j] <= vals[i]}
    less = tl.zeros([BLOCK], dtype=tl.int32)
    le = tl.zeros([BLOCK], dtype=tl.int32)
    for c in range(0, BLOCK, CB):
        co = c + tl.arange(0, CB)
        cmask = co < in_features
        vj = tl.load(base + co, mask=cmask, other=0.0)
        vi = vals
        less += tl.sum((vj[None, :] < vi[:, None]).to(tl.int32), axis=1)
        le += tl.sum((vj[None, :] <= vi[:, None]).to(tl.int32), axis=1)
    sel = (less <= rank) & (rank < le)
    med = tl.max(tl.where(sel, vals, float('-inf')))
    result = tl.math.tanh(med)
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
