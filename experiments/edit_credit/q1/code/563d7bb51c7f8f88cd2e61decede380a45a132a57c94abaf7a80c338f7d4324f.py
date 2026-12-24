import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_welford_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Single-pass Welford update: maintain running count / mean / M2 over the
    # whole tensor (each program reduces its own tile, then we combine).
    # Here we use a two-stage Welford: per-program partial (n, mean, m2) that is
    # merged in the second kernel. This kernel computes the per-program partial.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Sequential Welford over the tile: count/mean/m2 accumulate element-wise.
    count = tl.zeros((1,), dtype=tl.float32)
    mean = tl.zeros((1,), dtype=tl.float32)
    m2 = tl.zeros((1,), dtype=tl.float32)

    # Build a per-element index and do the Welford recurrence in a loop.
    for i in tl.range(0, BLOCK_SIZE):
        idx = pid * BLOCK_SIZE + i
        v = tl.load(x_ptr + idx, mask=idx < numel, other=0.0).to(tl.float32)
        ok = (idx < numel).to(tl.float32)
        n_new = count + ok
        delta = v - mean
        mean = mean + delta * ok / n_new
        delta2 = v - mean
        m2 = m2 + delta * delta2 * ok
        count = n_new

    tl.store(out_ptr + pid * 3 + 0, count)
    tl.store(out_ptr + pid * 3 + 1, mean)
    tl.store(out_ptr + pid * 3 + 2, m2)


@triton.jit
def _std_combine_kernel(part_ptr, out_ptr, nparts, BLOCK_SIZE: tl.constexpr):
    # Merge per-program Welford partials with the parallel-combination formula.
    count = tl.zeros((1,), dtype=tl.float32)
    mean = tl.zeros((1,), dtype=tl.float32)
    m2 = tl.zeros((1,), dtype=tl.float32)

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
    tl.store(out_ptr, std)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        BLOCK_SIZE = 1024
        nparts = triton.cdiv(numel, BLOCK_SIZE)

        device = x.device
        part = torch.empty(nparts * 3, dtype=torch.float32, device=device)
        out = torch.empty((), dtype=torch.float32, device=device)

        _std_welford_kernel[(nparts,)](x, part, numel, BLOCK_SIZE=BLOCK_SIZE)
        _std_combine_kernel[(1,)](part, out, nparts, BLOCK_SIZE=BLOCK_SIZE)
        return torch.all(out)
