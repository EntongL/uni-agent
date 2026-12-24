import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, y_ptr, N, min_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # split into num_splits chunks along the split dim, clamp each chunk to
    # [min_value, max_value], then concatenate back. Since clamp is elementwise
    # and each element belongs to exactly one contiguous chunk, the fused result
    # equals an elementwise clamp over the contiguous buffer.
    y = tl.clamp(x, min_value, max_value)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_kernel[grid](
            x, y, N,
            self.min_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
