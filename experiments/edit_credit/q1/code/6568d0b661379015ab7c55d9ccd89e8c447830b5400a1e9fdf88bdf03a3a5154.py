import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, total_rows, BLOCK: tl.constexpr):
    # x is [total_rows, N] contiguous; sort each row along dim=1 (N elements)
    # Use fixed grid of 256 programs, loop with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for row in range(pid, total_rows, num_progs):
        base = row * N
        idx = tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        # Compute ranks: for each element j, rank = count of i with vals[i] < vals[j]
        #   + count of i with vals[i] == vals[j] and i < j
        less = (vals[None, :] < vals[:, None]).to(tl.int32)
        eq_less_idx = ((vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])).to(tl.int32)
        ranks = tl.sum(less + eq_less_idx, axis=1)
        tl.store(out_ptr + base + ranks, idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        orig_shape = x.shape
        n_rows = orig_shape[0] * orig_shape[2] * orig_shape[3]
        x_2d = x.reshape(n_rows, self.input_dim)
        out = torch.empty_like(x_2d)
        N = self.input_dim
        BLOCK = triton.next_power_of_2(N)
        _argsort_kernel[(256,)](x_2d, out, N, n_rows, BLOCK=BLOCK)
        result = out.reshape(orig_shape)
        return torch.nan_to_num(result)
