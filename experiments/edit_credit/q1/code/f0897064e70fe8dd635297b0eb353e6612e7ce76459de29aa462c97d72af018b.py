import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(output_ptr, start, end, step, count, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    val = start + offs * step
    mask = offs < count
    tl.store(output_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        count = (end - start + step - 1) // step
        out = torch.empty(count, device=input_tensor.device, dtype=torch.int64)
        BLOCK = 16
        grid = ((count + BLOCK - 1) // BLOCK,)
        _arange_kernel[grid](out, start, end, step, count, BLOCK=BLOCK)
        return out
