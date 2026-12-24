import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    # out has shape (2, N) where N is the flattened size of each input.
    # out[0, :] = x1, out[1, :] = x2.
    # Each program processes a contiguous chunk of the N elements and writes
    # both stacked slices. Loop over tiles so a fixed grid covers the output.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, numel, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < numel
        v1 = tl.load(x1_ptr + n, mask=mask, other=0.0)
        v2 = tl.load(x2_ptr + n, mask=mask, other=0.0)
        tl.store(out_ptr + n, v1, mask=mask)
        tl.store(out_ptr + numel + n, v2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        numel = x1.numel()
        out = torch.empty((2,) + tuple(shape), dtype=x1.dtype, device=x1.device)
        BLOCK = 1024
        grid = (256,)
        _stack_kernel[grid](x1, x2, out, numel, BLOCK=BLOCK)
        return out
