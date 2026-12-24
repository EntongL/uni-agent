import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, start, end, step,
                   n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = start + offs.to(tl.float32) * step
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        # Reference forward computes x = torch.arange(start, end, step) and
        # returns x (the F.unfold(...) assignment is overwritten).  Reproduce
        # that 1-D arange in Triton.
        n = max(0, (end - start) // step)
        out = torch.empty(n, dtype=torch.float32, device=input_tensor.device)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _arange_kernel[grid](out, start, end, step, n, BLOCK=BLOCK)
        return out
