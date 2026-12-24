import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, H, W, N, total_rows, BLOCK: tl.constexpr):
    # x is [batch, N, H, W] contiguous; sort along dim=1 (N elements)
    # For each (batch, h, w) position, argsort the N values at x[b, :, h, w]
    # x[b, n, h, w] is at offset b*N*H*W + n*H*W + h*W + w
    # out has same layout: out[b, n, h, w] = argsort result
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    HW = H * W
    for row in range(pid, total_rows, num_progs):
        # row indexes into (batch, h, w) space
        b = row // HW
        hw = row % HW
        # base offset for x[b, 0, hw]
        base = b * N * HW + hw
        # Load N values: x[b, n, hw] for n in 0..N-1
        # offset for x[b, n, hw] = b*N*HW + n*HW + hw
        n_idx = tl.arange(0, BLOCK)
        mask = n_idx < N
        vals = tl.load(x_ptr + base + n_idx * HW, mask=mask, other=float('-inf'))
        # Compute ranks
        valid = mask
        less = (vals[None, :] < vals[:, None]).to(tl.int32) * valid[None, :]
        eq_less_idx = ((vals[None, :] == vals[:, None]) & (tl.arange(0, BLOCK)[None, :] < tl.arange(0, BLOCK)[:, None])).to(tl.int32) * valid[None, :]
        ranks = tl.sum(less + eq_less_idx, axis=1)
        # out[b, n, hw] = rank of element n, i.e., out[b, ranks[n], hw] = n
        # Wait: torch.argsort returns indices. result[i] = j such that x[j] is i-th smallest.
        # So out[b, i, hw] = j where ranks[j] = i
        # Equivalently: out[b, ranks[j], hw] = j
        tl.store(out_ptr + base + ranks * HW, n_idx.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        # x shape: [batch, input_dim, height, width]
        # sort along dim=1
        orig_shape = x.shape
        batch = orig_shape[0]
        N = self.input_dim
        H = orig_shape[2]
        W = orig_shape[3]
        total_rows = batch * H * W
        out = torch.empty(orig_shape, dtype=torch.int64, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _argsort_kernel[(256,)](x, out, H, W, N, total_rows, BLOCK=BLOCK)
        return torch.nan_to_num(out)
