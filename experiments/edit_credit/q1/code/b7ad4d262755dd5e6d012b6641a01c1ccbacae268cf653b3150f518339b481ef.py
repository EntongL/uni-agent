import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_log_clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # detect +/- infinity: magnitude exceeds max finite float32
    is_inf = tl.abs(x) > 3.4028234663852886e38
    x_clamped = tl.maximum(x, 1e-5)
    y = tl.log(x_clamped)
    y = tl.where(is_inf, 0.0, y)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_log_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
