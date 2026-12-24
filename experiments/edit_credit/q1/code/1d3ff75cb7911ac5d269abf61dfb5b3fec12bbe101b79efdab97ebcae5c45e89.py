import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, n, n_split, out_ptr, BLOCK_SIZE: tl.constexpr):
    # x layout: [n_split, n]  (each split row has n = split_size elements)
    # Each program computes the smooth_l1 mean over one row (vs uniform random target)
    pid = tl.program_id(0)
    base = x_ptr + pid * n
    total = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n
        x = tl.load(base + idx, mask=mask).to(tl.float32)
        r = tl.rand(idx, offset=pid * 1000003 + start)
        d = tl.abs(x - r)
        loss = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
        total += tl.sum(loss, axis=0)
    val = total / n
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        B, S = x.shape
        ns = self.split_size
        nsplit = S // ns
        x = x.contiguous()
        out = torch.empty(nsplit, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        _smooth_l1_kernel[(nsplit,)](x, ns, nsplit, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
