import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _hist_kernel(y_ptr, out_ptr, n_elements,
                 BINS: tl.constexpr, MIN_VAL: tl.constexpr, MAX_VAL: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    inv = 1.0 / (MAX_VAL - MIN_VAL)
    # local per-block histogram
    hloc = tl.zeros((BINS,), dtype=tl.int32)
    for base in range(0, n_elements, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.load(y_ptr + offs, mask=mask, other=0.0)
        idx = ((v - MIN_VAL) * inv).to(tl.int32)
        valid = (idx >= 0) & (idx < BINS) & mask
        for b in tl.static_range(BINS):
            hloc += tl.sum(tl.where(valid & (idx == b), 1, 0))
    for b in tl.static_range(BINS):
        c = tl.sum(tl.where(b == tl.arange(0, BINS), hloc, 0))
        tl.atomic_add(out_ptr + b, c)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK = 1024
        grid1 = (triton.cdiv(n_elements, BLOCK),)
        _max_kernel[grid1](x, y, n_elements, BLOCK_SIZE=BLOCK)

        out = torch.zeros(self.bins, device=x.device, dtype=torch.float32)
        grid2 = (256,)
        _hist_kernel[grid2](y, out, n_elements,
                            BINS=self.bins, MIN_VAL=self.min_bin, MAX_VAL=self.max_bin,
                            BLOCK_SIZE=BLOCK)
        return out
