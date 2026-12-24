import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_histc_kernel(
    x_ptr,
    out_ptr,
    numel,
    bins,
    min_val,
    max_val,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a slice of x.
    # Compute y = max(x, 0), then bin into histogram.
    # Use atomic_add into the output histogram.
    pid = tl.program_id(0)
    # Grid-stride loop over the flattened tensor.
    # Number of programs is fixed at launch (grid).
    # Each program processes BLOCK_SIZE elements per iteration, stepping by grid stride.
    stride = tl.num_programs(0) * BLOCK_SIZE
    base = pid * BLOCK_SIZE
    # Loop through all elements with grid stride
    for off in range(base, numel, stride):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # y = max(x, 0)
        y = tl.maximum(vals, 0.0)
        # Compute bin index: bin = floor((y - min_val) / (max_val - min_val) * bins)
        # Clip to [0, bins-1]; out-of-range values are ignored by histc
        # torch.histc: values in [min, max) are binned; value == max goes to last bin
        # bin_index = (y - min_val) / (max_val - min_val) * bins
        bin_float = (y - min_val) / (max_val - min_val) * bins
        bin_idx = tl.floor(bin_float).to(tl.int32)
        # torch.histc clamps: values < min go to bin 0, values >= max go to bin bins-1
        # Actually torch.histc: out-of-range values are ignored (not counted)
        # Wait - torch.histc behavior: values outside [min, max) are NOT counted
        # But value == max is counted in the last bin
        # Let me check: torch.histc counts values in [min, max). value == max goes to last bin.
        # Values < min or > max are not counted.
        # Since y = max(x, 0) >= 0, and min = -10, all y >= 0 > min, so no lower bound issue.
        # For upper bound: y > max (=10) should not be counted.
        # bin_idx in [0, bins) for valid values
        valid = (y >= min_val) & (y < max_val)
        # Also handle y == max_val -> last bin
        valid = valid | (y == max_val)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        # Only accumulate for valid values
        valid = valid & mask
        tl.atomic_add(out_ptr + bin_idx, valid.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros(self.bins, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 4096
        grid = (256,)
        _max_histc_kernel[grid](
            x, out, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
