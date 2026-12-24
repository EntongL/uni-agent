import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_eq_masked_fill_kernel(x_ptr, out_ptr, N, mask_value, fill_value,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.sqrt(x)
    is_eq = x == mask_value
    out = tl.where(is_eq, fill_value, x)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, mask_value, fill_value):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.mask_value = mask_value
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sqrt_eq_masked_fill_kernel[grid](
            x, out, N,
            float(self.mask_value), float(self.fill_value),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
