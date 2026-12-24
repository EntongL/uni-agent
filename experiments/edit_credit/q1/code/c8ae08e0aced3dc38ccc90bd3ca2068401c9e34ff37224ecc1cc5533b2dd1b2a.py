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
    pid = tl.program_id(0)
    total = rows * cols
    stride_row = cols
    b1 = total
    b2 = 2 * total
    for offset in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        r = idx // cols
        c = idx % cols
        in_off = r * stride_row + c

        v0 = tl.load(x0_ptr + in_off, mask=mask, other=0.0)
        tl.store(out_ptr + in_off, tl.math.tanh(v0), mask=mask)

        v1 = tl.load(x1_ptr + in_off, mask=mask, other=0.0)
        tl.store(out_ptr + b1 + in_off, tl.math.tanh(v1), mask=mask)

        v2 = tl.load(x2_ptr + in_off, mask=mask, other=0.0)
        tl.store(out_ptr + b2 + in_off, tl.math.tanh(v2), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, *inputs):
        n = len(inputs)
        rows, cols = inputs[0].shape
        out = torch.empty((n, rows, cols), dtype=inputs[0].dtype, device=inputs[0].device)
        BLOCK = 1024
        grid = (256,)
        _stack_tanh_kernel[grid](
            out,
            inputs[0],
            inputs[1],
            inputs[2],
            rows,
            cols,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
