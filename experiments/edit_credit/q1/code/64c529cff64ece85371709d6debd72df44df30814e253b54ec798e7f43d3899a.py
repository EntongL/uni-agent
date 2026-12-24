import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(
    input_ptr, target_ptr, out_ptr, weight_val, bias_val,
    num_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    stride = BLOCK_SIZE * total_programs
    start = pid * stride
    for i in range(start, num_elements, stride):
        idx = i + tl.arange(0, BLOCK_SIZE)
        inp = tl.load(input_ptr + idx)
        tgt = tl.load(target_ptr + idx)
        diff = inp - tgt
        loss = diff * diff
        result = bias_val + weight_val * loss
        tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        num_elements = input.numel()
        grid = (256,)
        w = weight.item() if isinstance(weight, torch.Tensor) else float(weight)
        b = bias.item() if isinstance(bias, torch.Tensor) else float(bias)
        _mse_addcmul_kernel[grid](input, target, out, w, b, num_elements, BLOCK_SIZE=256)
        return out
