import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(start, end, step, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # element i is valid when start + i*step < end
    valid = (start + offs * step) < end
    vals = start + offs * step
    tl.store(out_ptr + offs, vals, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        n = (end - start + step - 1) // step
        n = max(int(n), 0)
        x = torch.empty(n, device=input_tensor.device, dtype=torch.int64)
        if n > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _arange_kernel[grid](start, end, step, x, BLOCK_SIZE=BLOCK_SIZE)
        return x
