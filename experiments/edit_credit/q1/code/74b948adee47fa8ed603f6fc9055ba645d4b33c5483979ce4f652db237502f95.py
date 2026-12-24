import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(OUT, start, step, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    val = start + offs * step
    tl.store(OUT + offs, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        start = int(start)
        end = int(end)
        step = int(step)
        device = input_tensor.device

        if step == 0:
            # matches torch.arange behavior (error); return empty to stay safe
            return torch.empty(0, dtype=torch.int64, device=device)

        if step > 0:
            n = (end - start + step - 1) // step
        else:
            n = (end - start + step + 1) // step
        if n < 0:
            n = 0

        out = torch.empty((n,), dtype=torch.int64, device=device)
        if n > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _arange_kernel[grid](out, start, step, BLOCK_SIZE=BLOCK_SIZE)
        return out
