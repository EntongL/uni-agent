import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _histogram_kernel(data_ptr, hist_ptr, n_elements, BLOCK_SIZE: tl.constexpr, NUM_BINS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(data_ptr + offs, mask=mask, other=0.0)
    bin_idx = ((vals + 1.0) * (NUM_BINS / 2.0)).to(tl.int32)
    bin_idx = tl.minimum(tl.maximum(bin_idx, 0), NUM_BINS - 1)
    tl.atomic_add(hist_ptr + bin_idx, 1)


@triton.jit
def _compute_median_from_hist(hist_ptr, result_ptr, n_elements, NUM_BINS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    total_n = n_elements
    if total_n % 2 == 0:
        k_low = total_n // 2 - 1
        k_high = total_n // 2
    else:
        k_low = total_n // 2
        k_high = total_n // 2

    bin_offs = tl.arange(0, BLOCK_SIZE)
    mask = bin_offs < NUM_BINS
    counts = tl.load(hist_ptr + bin_offs, mask=mask, other=0)
    cumsum = tl.cumsum(counts)

    median_bin_low = tl.sum(tl.where(cumsum <= k_low, 1, 0).to(tl.int32))
    median_bin_high = tl.sum(tl.where(cumsum <= k_high, 1, 0).to(tl.int32))

    bin_width = 2.0 / NUM_BINS
    val_low = -1.0 + (median_bin_low + 0.5) * bin_width
    val_high = -1.0 + (median_bin_high + 0.5) * bin_width
    result = (val_low + val_high) / 2.0
    tl.store(result_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        TANH_BLOCK = 1024
        grid_tanh = (triton.cdiv(n_elements, TANH_BLOCK),)
        _tanh_kernel[grid_tanh](x, out, n_elements, BLOCK_SIZE=TANH_BLOCK)

        NUM_BINS = 65536
        HIST_BLOCK = 1024
        hist = torch.zeros(NUM_BINS, device=x.device, dtype=torch.int32)
        grid_hist = (triton.cdiv(n_elements, HIST_BLOCK),)
        _histogram_kernel[grid_hist](out, hist, n_elements, BLOCK_SIZE=HIST_BLOCK, NUM_BINS=NUM_BINS)

        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _compute_median_from_hist[(1,)](hist, result, n_elements, NUM_BINS=NUM_BINS, BLOCK_SIZE=65536)
        return result[0]
