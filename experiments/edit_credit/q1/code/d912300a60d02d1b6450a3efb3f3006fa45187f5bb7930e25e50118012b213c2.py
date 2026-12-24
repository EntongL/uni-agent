import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(
    OUT,
    START, END, STEP,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise range generation: out[i] = START + i * STEP for i in [0, n)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n = (END - START) // STEP
    mask = offs < n
    vals = (START + offs * STEP).to(OUT.dtype.element_ty)
    tl.store(OUT + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        # The reference returns x = torch.arange(start, end, step); the
        # F.unfold result is discarded. Reproduce that exact 1-D int64 range
        # in a Triton elementwise kernel.
        n = (end - start) // step
        out = torch.empty((n,), dtype=torch.int64, device=input_tensor.device)
        BLOCK_SIZE = 128
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _arange_kernel[grid](out, start, end, step, BLOCK_SIZE=BLOCK_SIZE)
        return out
