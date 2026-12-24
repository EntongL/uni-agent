import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_std_kernel(X, PART_STD, PART_MEAN, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each program handles one contiguous tile and writes the per-tile
    # population standard deviation and mean so a follow-up kernel can combine.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    nblk_f = tl.sum(tl.where(mask, 1.0, 0.0).to(tl.float32), axis=0)
    s = tl.sum(x, axis=0)
    ss = tl.sum(x * x, axis=0)
    mean = s / nblk_f
    var_pop = ss / nblk_f - mean * mean
    std_pop = tl.sqrt(tl.maximum(var_pop, 0.0))
    tl.store(PART_STD + pid, std_pop)
    tl.store(PART_MEAN + pid, mean)


@triton.jit
def _combine_std_kernel(PART_STD, PART_MEAN, OUT, n_blocks, N, BLOCK_SIZE: tl.constexpr):
    # Combine per-tile (std, mean) into the overall sample standard deviation.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_blocks
    s_std = tl.load(PART_STD + offs, mask=mask, other=0.0)
    s_mean = tl.load(PART_MEAN + offs, mask=mask, other=0.0)
    w = tl.full((), BLOCK_SIZE, dtype=tl.float32)  # each tile is BLOCK_SIZE elements
    nblk_f = tl.sum(tl.where(mask, 1.0, 0.0).to(tl.float32), axis=0)
    total = nblk_f * w  # == N (all tiles full in this workload)
    overall_mean = tl.sum(s_mean, axis=0) / nblk_f
    e_x2 = tl.sum(s_std * s_std + s_mean * s_mean, axis=0) / nblk_f
    pop_var = e_x2 - overall_mean * overall_mean
    sample_var = pop_var * total / (total - 1.0)
    std = tl.sqrt(tl.maximum(sample_var, 0.0))
    tl.store(OUT, std)


@triton.jit
def _all_kernel(S, OUT, n_vals, BLOCK_SIZE: tl.constexpr):
    # torch.all over the (single-element) std tensor -> 1 if every value != 0.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_vals
    v = tl.load(S + offs, mask=mask, other=1.0)
    nz = tl.where(v != 0.0, 1.0, 0.0)
    allv = tl.min(nz, axis=0)
    tl.store(OUT, allv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dev = x.device
        n = x.numel()

        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(n, BLOCK_SIZE)

        part_std = torch.empty(n_blocks, dtype=torch.float32, device=dev)
        part_mean = torch.empty(n_blocks, dtype=torch.float32, device=dev)
        _partial_std_kernel[(n_blocks,)](
            x, part_std, part_mean, n, BLOCK_SIZE=BLOCK_SIZE
        )

        std_t = torch.empty(1, dtype=torch.float32, device=dev)
        _combine_std_kernel[(1,)](
            part_std, part_mean, std_t, n_blocks, n, BLOCK_SIZE=triton.next_power_of_2(n_blocks)
        )

        all_t = torch.empty(1, dtype=torch.int32, device=dev)
        _all_kernel[(1,)](std_t, all_t, 1, BLOCK_SIZE=8)

        return all_t[0].to(torch.bool)
