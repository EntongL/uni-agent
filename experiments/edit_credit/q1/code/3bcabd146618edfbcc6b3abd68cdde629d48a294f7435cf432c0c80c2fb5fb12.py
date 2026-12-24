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
def _coarse_hist_kernel(x_ptr, hist_ptr, n_elements, BLOCK: tl.constexpr, NBINS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    bin_idx = tl.minimum(tl.maximum(((x + 1.0) * (NBINS / 2.0)).to(tl.int32), 0), NBINS - 1)
    tl.atomic_add(hist_ptr + bin_idx, 1, mask=mask)


@triton.jit
def _find_coarse_bin(hist_ptr, out_bin_ptr, out_prefix_ptr, n_elements, NBINS: tl.constexpr):
    # Find the coarse bin containing the median and the prefix sum before it
    offs = tl.arange(0, NBINS)
    counts = tl.load(hist_ptr + offs)
    cum = tl.cumsum(counts)
    target = n_elements // 2
    bin_idx = tl.min(tl.where(cum >= target, offs, NBINS - 1))
    # Prefix sum = cum[bin_idx] - counts[bin_idx]
    prefix = tl.min(tl.where(offs == bin_idx, cum - counts, 0))
    tl.store(out_bin_ptr, bin_idx)
    tl.store(out_prefix_ptr, prefix)


@triton.jit
def _fine_hist_kernel(x_ptr, hist_ptr, n_elements, coarse_bin, prefix_sum,
                      NBINS_COARSE: tl.constexpr, NBINS_FINE: tl.constexpr, BLOCK: tl.constexpr):
    # Build fine histogram within the coarse bin containing the median
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    bin_width_coarse = 2.0 / NBINS_COARSE
    lo = -1.0 + coarse_bin * bin_width_coarse
    hi = lo + bin_width_coarse
    # Only count elements in this coarse bin
    in_bin = (x >= lo) & (x < hi)
    # Fine bin index
    fine_idx = tl.minimum(tl.maximum(((x - lo) * (NBINS_FINE / bin_width_coarse)).to(tl.int32), 0), NBINS_FINE - 1)
    tl.atomic_add(hist_ptr + fine_idx, 1, mask=mask & in_bin)


@triton.jit
def _fine_median_kernel(hist_ptr, out_ptr, coarse_bin, prefix_sum, n_elements,
                        NBINS_COARSE: tl.constexpr, NBINS_FINE: tl.constexpr):
    # Find the exact median within the fine histogram
    target = n_elements // 2
    target_local = target - prefix_sum
    # Process fine histogram in chunks to avoid local buffer overflow
    CHUNK: tl.constexpr = 256
    n_chunks = NBINS_FINE // CHUNK
    running_sum = tl.zeros((1,), dtype=tl.int32)
    result_val = tl.zeros((1,), dtype=tl.float32)
    for i in range(0, n_chunks):
        offs = i * CHUNK + tl.arange(0, CHUNK)
        counts = tl.load(hist_ptr + offs)
        cum = tl.cumsum(counts)
        chunk_total = tl.sum(counts)
        if running_sum + chunk_total >= target_local:
            local_target = target_local - running_sum
            bin_in_chunk = tl.min(tl.where(cum >= local_target, tl.arange(0, CHUNK), CHUNK - 1))
            fine_idx = i * CHUNK + bin_in_chunk
            bin_width_coarse = 2.0 / NBINS_COARSE
            lo = -1.0 + coarse_bin * bin_width_coarse
            bin_width_fine = bin_width_coarse / NBINS_FINE
            center = lo + (fine_idx + 0.5) * bin_width_fine
            result_val = center
        running_sum = running_sum + chunk_total
    tl.store(out_ptr, result_val)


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

        # Step 2: Coarse histogram
        NBINS_COARSE = 256
        coarse_hist = torch.zeros(NBINS_COARSE, device=device, dtype=torch.int32)
        BLOCK_HIST = 4096
        grid_hist = (triton.cdiv(n_elements, BLOCK_HIST),)
        _coarse_hist_kernel[grid_hist](tanh_out, coarse_hist, n_elements, BLOCK=BLOCK_HIST, NBINS=NBINS_COARSE, num_warps=8)

        # Step 3: Find coarse bin and prefix
        coarse_bin = torch.empty(1, device=device, dtype=torch.int32)
        prefix_sum = torch.empty(1, device=device, dtype=torch.int32)
        _find_coarse_bin[(1,)](coarse_hist, coarse_bin, prefix_sum, n_elements, NBINS=NBINS_COARSE, num_warps=8)

        # Step 4: Fine histogram within that coarse bin
        NBINS_FINE = 4096
        fine_hist = torch.zeros(NBINS_FINE, device=device, dtype=torch.int32)
        _fine_hist_kernel[grid_hist](tanh_out, fine_hist, n_elements, coarse_bin, prefix_sum,
                                     NBINS_COARSE=NBINS_COARSE, NBINS_FINE=NBINS_FINE, BLOCK=BLOCK_HIST, num_warps=8)

        # Step 5: Find median from fine histogram
        result = torch.empty(1, device=device, dtype=x.dtype)
        _fine_median_kernel[(1,)](fine_hist, result, coarse_bin, prefix_sum, n_elements,
                                  NBINS_COARSE=NBINS_COARSE, NBINS_FINE=NBINS_FINE, num_warps=8)

        return result
