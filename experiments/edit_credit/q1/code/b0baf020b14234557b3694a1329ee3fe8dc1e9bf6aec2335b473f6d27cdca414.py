import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    dim_size,
    BLOCK: tl.constexpr,
):
    # Reference: x = floor(x); out = stack([x] * dim_size, dim=1)
    # Input shape: (N,). Output shape: (N, dim_size), where every
    # output[i, k] == floor(x[i]) for all k.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = n_elements * dim_size
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        i = offs // dim_size
        x = tl.load(x_ptr + i, mask=mask, other=0.0)
        v = tl.floor(x)
        tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim_size):
        super().__init__()
        self.dim_size = dim_size

    def forward(self, x):
        n = x.numel()
        out_shape = list(x.shape)
        out_shape.insert(1, self.dim_size)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = n * self.dim_size
        if total == 0:
            return out
        BLOCK = 256
        grid = (256,)
        _floor_stack_kernel[grid](x, out, n, self.dim_size, BLOCK=BLOCK)
        return out
