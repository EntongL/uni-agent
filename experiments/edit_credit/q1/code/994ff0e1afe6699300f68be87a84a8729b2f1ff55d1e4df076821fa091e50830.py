import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    weight = tl.load(weight_ptr)
    bias = tl.load(bias_ptr)

    inp = tl.load(input_ptr + offsets, mask=mask)
    tgt = tl.load(target_ptr + offsets, mask=mask)

    diff = inp - tgt
    loss = diff * diff
    result = bias + weight * loss

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        inp = input.contiguous()
        tgt = target.contiguous()
        out = torch.empty_like(inp)
        n_elements = inp.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _mse_addcmul_kernel[grid](
            inp,
            tgt,
            weight,
            bias,
            out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
