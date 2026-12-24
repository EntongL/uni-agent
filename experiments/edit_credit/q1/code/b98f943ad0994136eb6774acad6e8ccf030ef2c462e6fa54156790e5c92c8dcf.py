import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _hist_kernel(x_ptr, hist_ptr, n_elements, BLOCK: tl.constexpr, NBINS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    bin_idx = tl.minimum(tl.maximum(((x + 1.0) * (NBINS / 2.0)).to(tl.int32), 0), NBINS - 1)
    tl.atomic_add(hist_ptr + bin_idx, 1, mask=mask)


@triton.jit
def _median_from_hist(hist_ptr, out_ptr, n_elements, NBINS: tl.constexpr):
    # Use smaller NBINS to fit in local buffer
    # Process in two halves to reduce local buffer usage
    half: tl.constexpr = NBINS // 2
    offs1 = tl.arange(0, half)
    offs2 = half + tl.arange(0, half)
    counts1 = tl.load(hist_ptr + offs1)
    counts2 = tl.load(hist_ptr + offs2)
    cum1 = tl.cumsum(counts1)
    total1 = tl.sum(counts1)
    cum2 = total1 + tl.cumsum(counts2)
    target = n_elements // 2
    # Check if median is in first half
    max_cum1 = tl.max(cum1)
    in_first = max_cum1 >= target
    bin_in_first = tl.min(tl.where(cum1 >= target, offs1, half - 1))
    bin_in_second = tl.min(tl.where(cum2 >= target, offs2, NBINS - 1))
    bin_idx = tl.where(in_first, bin_in_first, bin_in_second)
    bin_width = 2.0 / NBINS
    center = -1.0 + (bin_idx + 0.5) * bin_width
    tl.store(out_ptr, center)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        device = x.device

        # Step 1: Compute tanh
        tanh_out = torch.empty_like(x)
        BLOCK_TANH = 4096
        grid_tanh = (triton.cdiv(n_elements, BLOCK_TANH),)
        _tanh_kernel[grid_tanh](x, tanh_out, n_elements, BLOCK=BLOCK_TANH, num_warps=8)

        # Step 2: Build histogram
        NBINS = 16384
        hist = torch.zeros(NBINS, device=device, dtype=torch.int32)
        BLOCK_HIST = 4096
        grid_hist = (triton.cdiv(n_elements, BLOCK_HIST),)
        _hist_kernel[grid_hist](tanh_out, hist, n_elements, BLOCK=BLOCK_HIST, NBINS=NBINS, num_warps=8)

        # Step 3: Find median from histogram
        result = torch.empty(1, device=device, dtype=x.dtype)
        _median_from_hist[(1,)](hist, result, n_elements, NBINS=NBINS, num_warps=8)

        return result
