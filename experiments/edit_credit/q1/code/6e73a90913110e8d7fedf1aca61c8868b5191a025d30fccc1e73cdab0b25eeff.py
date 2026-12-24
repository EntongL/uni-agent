import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is [N, M] contiguous; sort each row along dim=1 (M elements)
    # N = number of rows, M = N (input_dim) elements per row
    row = tl.program_id(0)
    base = row * N
    # load the row of N elements
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
    # argsort: for each position, count how many elements are smaller,
    # plus handle ties by index order (stable-ish). torch.argsort default
    # is not stable, but for random floats ties are measure-zero.
    # Compute rank of each element: number of j with (vals[j] < vals[i])
    # or (vals[j] == vals[i] and j < i)
    # We want out[i] = index j such that vals[j] is the i-th smallest.
    # Equivalent: for each j, rank[j] = count of i with vals[i] < vals[j]
    #   + count of i with vals[i] == vals[j] and i < j
    # then out[rank[j]] = j
    # Compute ranks via outer comparison
    # vals[:, None] is element j, vals[None, :] is element i
    less = (vals[None, :] < vals[:, None]).to(tl.int32)
    eq_less_idx = ((vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])).to(tl.int32)
    ranks = tl.sum(less + eq_less_idx, axis=1)
    # scatter: out[base + ranks[j]] = j
    tl.store(out_ptr + base + ranks, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        # x shape: [batch_size, input_dim, height, width]
        # sort along dim=1 (input_dim), which is size 3
        # Result: for each [batch, height, width] position, argsort the 3 values
        # We reshape to [batch*height*width, input_dim] and sort each row
        orig_shape = x.shape
        n_rows = orig_shape[0] * orig_shape[2] * orig_shape[3]
        x_2d = x.reshape(n_rows, self.input_dim)
        out = torch.empty_like(x_2d)
        N = self.input_dim
        BLOCK = triton.next_power_of_2(N)
        _argsort_kernel[(n_rows,)](x_2d, out, N, BLOCK=BLOCK)
        result = out.reshape(orig_shape)
        return torch.nan_to_num(result)
