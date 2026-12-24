import torch
import triton
import triton.language as tl


# Kernel 1: per-column counts of True in the triu mask (mask True where col >= row).
# count[j] = max(0, j - R + 1) for j in [0, C).
@triton.jit
def _count_kernel(C, R, counts_ptr):
    j = tl.program_id(0)
    c = tl.where(j >= R - 1, j - R + 1, 0)
    tl.store(counts_ptr + j, c)


# Kernel 2: build prefix sums of counts (inclusive). prefix[j] = sum_{k<=j} count[k].
@triton.jit
def _prefix_kernel(C, counts_ptr, prefix_ptr):
    j = tl.program_id(0)
    # load counts[0..j] inclusive
    offs = tl.arange(0, C)
    m = offs <= j
    vals = tl.load(counts_ptr + offs, mask=m, other=0)
    s = tl.sum(vals)
    tl.store(prefix_ptr + j, s)


# Kernel 3: for each column j, scatter x[0..count[j]-1, j] into out at positions
# [prefix[j-1], prefix[j]) where prefix[-1]=0.
@triton.jit
def _scatter_kernel(x_ptr, counts_ptr, prefix_ptr, out_ptr, C, R):
    j = tl.program_id(0)
    cj = tl.load(counts_ptr + j)
    base = tl.where(j > 0, tl.load(prefix_ptr + (j - 1)), 0)
    i = tl.arange(0, R)
    m = i < cj
    xval = tl.load(x_ptr + i * C + j, mask=m)
    tl.store(out_ptr + base + i, xval, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        dev = x.device
        counts = torch.empty(C, dtype=torch.int32, device=dev)
        prefix = torch.empty(C, dtype=torch.int32, device=dev)

        total = (C - R + 1) * C // 2 if C >= R else 0
        out = torch.empty(total, dtype=x.dtype, device=dev)

        _count_kernel[(C,)](C, R, counts)
        _prefix_kernel[(C,)](C, counts, prefix)
        _scatter_kernel[(C,)](x, counts, prefix, out, C, R)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
