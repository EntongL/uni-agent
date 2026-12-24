import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_welford_kernel(x_ptr, part_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Per-program single-pass Welford: maintain scalar running count / mean / M2
    # over this program's tile using a per-element recurrence.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE

    count = 0.0
    mean = 0.0
    m2 = 0.0

    for i in tl.range(0, BLOCK_SIZE):
        idx = base + i
        ok = idx < numel
        v = tl.load(x_ptr + idx, mask=ok, other=0.0).to(tl.float32)
        okf = tl.where(ok, 1.0, 0.0)
        n_new = count + okf
        delta = v - mean
        mean = mean + delta * okf / n_new
        delta2 = v - mean
        m2 = m2 + delta * delta2 * okf
        count = n_new

    tl.store(part_ptr + pid * 3 + 0, count)
    tl.store(part_ptr + pid * 3 + 1, mean)
    tl.store(part_ptr + pid * 3 + 2, m2)


@triton.jit
def _std_combine_kernel(part_ptr, std_ptr, nparts):
    # Merge per-program Welford partials with the parallel-combination formula
    # to obtain the sample standard deviation (ddof=1).
    count = 0.0
    mean = 0.0
    m2 = 0.0

    for p in tl.range(0, nparts):
        cn = tl.load(part_ptr + p * 3 + 0)
        mn = tl.load(part_ptr + p * 3 + 1)
        mm2 = tl.load(part_ptr + p * 3 + 2)
        n_new = count + cn
        delta = mn - mean
        mean = mean + delta * cn / n_new
        m2 = m2 + mm2 + delta * delta * (count * cn) / n_new
        count = n_new

    var = m2 / (count - 1.0)
    std = tl.sqrt(var)
    tl.store(std_ptr, std)


@triton.jit
def _all_kernel(std_ptr, out_ptr):
    # torch.all over the (single) std value: true iff it is non-zero.
    std = tl.load(std_ptr)
    res = std != 0.0
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        BLOCK_SIZE = 1024
        nparts = triton.cdiv(numel, BLOCK_SIZE)

        device = x.device
        part = torch.empty(nparts * 3, dtype=torch.float32, device=device)
        std_val = torch.empty((), dtype=torch.float32, device=device)
        out = torch.empty((), dtype=torch.bool, device=device)

        _std_welford_kernel[(nparts,)](x, part, numel, BLOCK_SIZE=BLOCK_SIZE)
        _std_combine_kernel[(1,)](part, std_val, nparts)
        _all_kernel[(1,)](std_val, out)
        return out
