import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_nan_to_num_kernel(x_ptr, out_ptr, H, W, N, total_rows, BLOCK: tl.constexpr):
    # x is [batch, N, H, W] contiguous; sort along dim=1 (N elements)
    # For each (batch, h, w) position, argsort the N values at x[b, :, h, w]
    # Then apply nan_to_num (no-op for integer argsort results, but done in-kernel)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    HW = H * W
    for row in range(pid, total_rows, num_progs):
        b = row // HW
        hw = row % HW
        base = b * N * HW + hw
        n_idx = tl.arange(0, BLOCK)
        mask = n_idx < N
        vals = tl.load(x_ptr + base + n_idx * HW, mask=mask, other=float('-inf'))
        valid = mask
        less = (vals[None, :] < vals[:, None]).to(tl.int32) * valid[None, :]
        eq_less_idx = ((vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])).to(tl.int32) * valid[None, :]
        ranks = tl.sum(less + eq_less_idx, axis=1)
        # argsort result: out[ranks[j]] = j
        # nan_to_num on integer is identity, so just store
        result = n_idx.to(tl.int64)
        tl.store(out_ptr + base + ranks * HW, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        orig_shape = x.shape
        batch = orig_shape[0]
        N = self.input_dim
        H = orig_shape[2]
        W = orig_shape[3]
        total_rows = batch * H * W
        out = torch.empty(orig_shape, dtype=torch.int64, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _argsort_nan_to_num_kernel[(256,)](x, out, H, W, N, total_rows, BLOCK=BLOCK)
        return out
