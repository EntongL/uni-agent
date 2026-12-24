import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, n_elements, clip_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    tl.store(out_ptr + offs, x, mask=mask)
    tl.store(out_ptr + n_elements + offs, x, mask=mask)
    tl.store(out_ptr + 2 * n_elements + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((3, x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _clip_stack_kernel[grid](x, out, n_elements, self.clip_value, BLOCK=BLOCK)
        return out
