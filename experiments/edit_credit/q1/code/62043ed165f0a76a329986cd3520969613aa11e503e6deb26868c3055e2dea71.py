import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(
    out_ptr,
    start,
    step,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    # element value = start + offs * step  (matches torch.arange(start, end, step))
    val = start + offs * step
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        n = max(0, (end - start + step - 1) // step)
        out = torch.empty((n,), dtype=torch.int64, device=input_tensor.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _arange_kernel[grid](out, start, step, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
