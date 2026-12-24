import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = x >= threshold
        tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _normalize_kernel(y_ptr, out_ptr, width, n_rows, BLOCK: tl.constexpr):
    # Normalize each row of length `width` (last dim) by its L2 norm.
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    base = row * width
    y = tl.load(y_ptr + base + offs, mask=mask, other=0.0)
    norm = tl.sqrt(tl.sum(y * y))
    tl.store(out_ptr + base + offs, y / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold
        self.input_shape = input_shape

    def forward(self, x, y):
        x_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        y_out = torch.empty_like(y)
        n_elements = x.numel()
        width = y.shape[-1]
        n_rows = y.numel() // width
        BLOCK = 1024
        _ge_kernel[(256,)](x, x_out, self.threshold, n_elements, BLOCK=BLOCK)
        _normalize_kernel[(n_rows,)](y, y_out, width, n_rows, BLOCK=BLOCK)
        return x_out, y_out
