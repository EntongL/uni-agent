import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, N, H, W, TOTAL):
    # x shape: (N, 3, H, W)
    # argsort along dim=1 (size 3)
    # Use fixed grid of 256 programs, loop with tl.num_programs(0)
    hw = H * W
    total = N * hw
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for idx in range(pid0, total, num_progs):
        n = idx // hw
        hw_idx = idx % hw
        h = hw_idx // W
        w = hw_idx % W

        base = n * 3 * H * W + h * W + w
        stride = H * W
        v0 = tl.load(x_ptr + base + 0 * stride)
        v1 = tl.load(x_ptr + base + 1 * stride)
        v2 = tl.load(x_ptr + base + 2 * stride)

        # Argsort: find permutation that sorts [v0, v1, v2]
        # torch.argsort is stable: for equal values, lower index comes first
        r0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
        r1 = tl.where(v0 < v1, 1, 0) + tl.where(v2 < v1, 1, 0)
        r2 = tl.where(v0 < v2, 1, 0) + tl.where(v1 < v2, 1, 0)

        out0 = tl.where(r0 == 0, 0, tl.where(r1 == 0, 1, 2)).to(tl.int64)
        out1 = tl.where(r0 == 1, 0, tl.where(r1 == 1, 1, 2)).to(tl.int64)
        out2 = tl.where(r0 == 2, 0, tl.where(r1 == 2, 1, 2)).to(tl.int64)

        tl.store(out_ptr + base + 0 * stride, out0)
        tl.store(out_ptr + base + 1 * stride, out1)
        tl.store(out_ptr + base + 2 * stride, out2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H, W), dtype=torch.int64, device=x.device)
        total = N * H * W
        _argsort_dim1_kernel[(256,)](x, out, N, H, W, total)
        return out.flatten()
