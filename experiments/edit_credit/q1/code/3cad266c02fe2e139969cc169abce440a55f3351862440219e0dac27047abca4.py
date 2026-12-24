import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(input_ptr, target_ptr, weight_ptr, bias_ptr, out_ptr,
                        n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    weight = tl.load(weight_ptr)
    bias = tl.load(bias_ptr)
    for base in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offsets = base + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        inp = tl.load(input_ptr + offsets, mask=mask)
        tgt = tl.load(target_ptr + offsets, mask=mask)
        diff = inp - tgt
        sq = diff * diff
        out = bias + weight * sq
        tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        input = input.contiguous()
        target = target.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        out = torch.empty_like(input)
        n_elements = input.numel()

        BLOCK_SIZE = 1024
        grid = 256
        _mse_addcmul_kernel[(grid,)](
            input, target, weight, bias, out, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
