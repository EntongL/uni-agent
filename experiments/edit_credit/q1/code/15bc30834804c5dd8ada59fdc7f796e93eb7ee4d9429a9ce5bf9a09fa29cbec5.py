import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(x_ptr, out_ptr, clamp_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0.0)
    clamp_min_value = tl.load(clamp_ptr)
    y = tl.math.tanh(x)
    y = tl.where(y < clamp_min_value, clamp_min_value, y)
    tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self._clamp_min_value = float(clamp_min_value)

    def forward(self, x):
        out = torch.empty_like(x)
        clamp_buf = torch.tensor([self._clamp_min_value], dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 32
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_clamp_min_kernel[grid](
            x, out, clamp_buf, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=2,
        )
        return out
