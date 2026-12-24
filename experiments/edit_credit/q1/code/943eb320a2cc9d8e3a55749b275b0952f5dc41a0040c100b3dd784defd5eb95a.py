import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log1p_kernel(
    X, OUT,
    max_val, log1p_scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    mv = tl.full((BLOCK_SIZE,), max_val, dtype=x.dtype)
    m = tl.maximum(x, mv)
    scaled = m * log1p_scale
    # log1p(scaled) == log(scaled + 1); here scaled + 1 >= 1 so this is well-conditioned.
    y = tl.log(scaled + 1.0)
    tl.store(OUT + block_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = max_val
        self.log1p_scale = log1p_scale

    def forward(self, x):
        out = torch.empty_like(x)
        x_contig = x.contiguous()
        n_elements = x_contig.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _maximum_log1p_kernel[grid](
            x_contig, out,
            self.max_val, self.log1p_scale,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
