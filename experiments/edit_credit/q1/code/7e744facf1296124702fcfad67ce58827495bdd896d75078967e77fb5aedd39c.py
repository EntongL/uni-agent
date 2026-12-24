import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_relu_kernel(
    a_ptr, b_ptr, out_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0)
    b = tl.load(b_ptr + offs, mask=mask, other=0)
    result = tl.maximum(a * b, 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.half_channels = in_channels // 2

    def forward(self, x):
        x = x.contiguous()
        batch_size, in_channels, seq_length = x.shape
        half = self.half_channels
        a = x[:, :half, :].contiguous()
        b = x[:, half:, :].contiguous()
        out = torch.empty(batch_size, half, seq_length, device=x.device, dtype=x.dtype)
        total = batch_size * half * seq_length
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_relu_kernel[grid](a, b, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
