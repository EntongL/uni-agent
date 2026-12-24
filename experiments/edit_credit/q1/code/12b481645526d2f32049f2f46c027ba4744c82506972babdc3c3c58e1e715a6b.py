import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_argsort_kernel(x_ptr, out_ptr, input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    vals = tl.load(x_ptr + row * input_size + offs, mask=mask, other=float('inf'))
    vals = tl.abs(vals)
    # argsort: for each position, count how many elements are strictly smaller,
    # plus count of equal elements with smaller index (stable tie-break).
    # rank[i] = sum_j (vals[j] < vals[i]) + sum_j (vals[j] == vals[i] & j < i)
    # We compute the rank for each element, then scatter indices by rank.
    # For a full sort of indices by value:
    #   result[rank[i]] = i
    # Compute rank via pairwise comparison.
    # vals shape [BLOCK]; we need for each i: number of j with vals[j] < vals[i],
    # plus number of j with vals[j] == vals[i] and j < i.
    less = tl.sum((vals[None, :] < vals[:, None]).to(tl.int32), axis=1)
    # equal with smaller index
    eq = (vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])
    rank = less + tl.sum(eq.to(tl.int32), axis=1)
    # scatter: out[rank[i]] = i
    tl.store(out_ptr + row * input_size + rank, offs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        grid = (x.shape[0],)
        _abs_argsort_kernel[grid](x, out, self.input_size, BLOCK=self.input_size)
        return out
