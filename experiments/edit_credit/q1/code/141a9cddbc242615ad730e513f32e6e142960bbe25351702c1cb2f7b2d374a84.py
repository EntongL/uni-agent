import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _like_maximum_log1p_kernel(
    x_ptr,
    out_ptr,
    max_val,
    log1p_scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    xm = tl.maximum(x, tl.full((), max_val, dtype=x.dtype))
    y = xm * log1p_scale
    # log1p(y) == log(1 + y); y >= max_val*log1p_scale >= 0 here so 1+y is well-conditioned
    one = tl.full((), 1.0, dtype=x.dtype)
    y = tl.log(one + y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = float(max_val)
        self.log1p_scale = float(log1p_scale)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        _like_maximum_log1p_kernel[(nprog,)](
            x, out,
            self.max_val,
            self.log1p_scale,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
