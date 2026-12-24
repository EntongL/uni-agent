import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    w_ptr,
    b_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    w = tl.load(w_ptr)
    b = tl.load(b_ptr)

    diff = x - y
    loss = diff * diff
    result = b + w * loss

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        input = input.contiguous()
        target = target.contiguous()
        out = torch.empty_like(input)
        total_elements = input.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _mse_addcmul_kernel[grid](
            input,
            target,
            out,
            weight,
            bias,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
