import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(
    out_ptr,
    x0_ptr,
    x1_ptr,
    x2_ptr,
    rows,
    cols,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    rc = rows * cols
    total = 3 * rc

    for offset in range(pid * BLOCK, total, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        # Decompose linear index: input (i), row (r), col (c)
        c = idx % cols
        r = (idx // cols) % rows
        i = idx // rc
        src = r * cols + c  # offset within each input tensor

        x = tl.load(x0_ptr + src, mask=mask & (i == 0), other=0.0)
        x += tl.load(x1_ptr + src, mask=mask & (i == 1), other=0.0)
        x += tl.load(x2_ptr + src, mask=mask & (i == 2), other=0.0)

        y = tl.math.tanh(x)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, *inputs):
        x0, x1, x2 = inputs
        rows, cols = x0.shape
        out = torch.empty((3, rows, cols),
                          device=x0.device, dtype=x0.dtype)

        BLOCK = 1024
        grid = (256,)
        _stack_tanh_kernel[grid](
            out, x0, x1, x2, rows, cols,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
