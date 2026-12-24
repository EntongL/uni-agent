import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, start, end, step, BLOCK: tl.constexpr):
    n = (end - start) // step
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(out_ptr + off, start + off * step, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        n = (end - start) // step
        x = torch.empty(n, dtype=torch.int64, device=input_tensor.device)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _arange_kernel[grid](x, start, end, step, BLOCK=BLOCK)
        return x
