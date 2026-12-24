import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(
    x_ptr,
    hist_ptr,
    add_scalar,
    n_elements,
    min_val,
    max_val,
    bins,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    y = x + add_scalar

    range_val = max_val - min_val
    # bin index as torch.histc computes: floor((y - min) * bins / range)
    raw = (y - min_val) * bins / range_val
    idx = tl.floor(raw).to(tl.int32)

    # include if min <= y <= max
    valid = (y >= min_val) & (y <= max_val) & mask
    # clamp idx into [0, bins-1]
    idx_clamped = tl.maximum(0, tl.minimum(idx, bins - 1))

    hptr = hist_ptr + idx_clamped
    tl.atomic_add(hptr, 1.0, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        x = x.contiguous()
        bins = 10
        min_val = 0.0
        max_val = 1.0
        dev = x.device
        hist = torch.zeros(bins, dtype=torch.float32, device=dev)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_histc_kernel[grid](
            x, hist,
            self.add_scalar,
            n_elements,
            min_val, max_val, bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
