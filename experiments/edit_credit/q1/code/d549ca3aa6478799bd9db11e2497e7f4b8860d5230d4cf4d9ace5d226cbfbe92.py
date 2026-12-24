import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, start, end, step, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    vals = start + offs * step
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        # The reference assigns F.unfold to x and then overwrites it with
        # torch.arange(start, end, step); the actual returned tensor is the
        # arange result.  Reproduce that arange with a real Triton kernel.
        if step == 0:
            raise ValueError("step must not be zero")
        if (end - start) * step <= 0:
            return torch.empty(0, dtype=torch.int64, device=input_tensor.device)
        numel = (end - start + step - 1) // step
        out = torch.empty(numel, dtype=torch.int64, device=input_tensor.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _arange_kernel[grid](out, start, end, step, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
