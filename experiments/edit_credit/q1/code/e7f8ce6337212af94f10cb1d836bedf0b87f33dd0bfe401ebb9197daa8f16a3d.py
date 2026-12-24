import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, total_rows, BLOCK: tl.constexpr):
    # x is [total_rows, N] contiguous float; out is [total_rows, N] int64
    # sort each row along dim=1 (N elements), store argsort indices
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for row in range(pid, total_rows, num_progs):
        base = row * N
        idx = tl.arange(0, BLOCK)
        mask = idx < N
        # Use a large negative value for padding so padded elements sort first
        # but we only care about ranks of valid elements
        vals = tl.load(x_ptr + base + idx, mask=mask, other=float('-inf'))
        # For rank computation, we need to only count valid elements
        # rank[j] = count of valid i where vals[i] < vals[j] or (vals[i] == vals[j] and i < j)
        # Mask out invalid elements in the comparison
        valid = mask  # [BLOCK]
        # less[i,j] = 1 if vals[j] < vals[i] and both valid
        # We want for each j: rank[j] = sum over i of (vals[i] < vals[j]) * valid[i] * valid[j]
        #                           + sum over i of (vals[i] == vals[j]) * (i < j) * valid[i] * valid[j]
        # vals[:, None] is j (row), vals[None, :] is i (col)
        less = (vals[None, :] < vals[:, None]).to(tl.int32) * valid[None, :]
        eq_less_idx = ((vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])).to(tl.int32) * valid[None, :]
        ranks = tl.sum(less + eq_less_idx, axis=1)
        # out[ranks[j]] = j for valid j
        tl.store(out_ptr + base + ranks, idx.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        orig_shape = x.shape
        n_rows = orig_shape[0] * orig_shape[2] * orig_shape[3]
        x_2d = x.reshape(n_rows, self.input_dim)
        out = torch.empty(n_rows, self.input_dim, dtype=torch.int64, device=x.device)
        N = self.input_dim
        BLOCK = triton.next_power_of_2(N)
        _argsort_kernel[(256,)](x_2d, out, N, n_rows, BLOCK=BLOCK)
        result = out.reshape(orig_shape)
        return torch.nan_to_num(result)
