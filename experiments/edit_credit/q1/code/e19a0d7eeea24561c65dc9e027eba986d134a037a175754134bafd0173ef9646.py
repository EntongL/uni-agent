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
    n_inputs,
    rows,
    cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = rows * cols
    stride_row = cols
    for offset in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total
        r = idx // cols
        c = idx % cols
        in_off = r * stride_row + c

        # input 0 -> out batch 0
        v0 = tl.load(x0_ptr + in_off, mask=mask, other=0.0)
        tl.store(out_ptr + in_off, tl.math.tanh(v0), mask=mask)

        # input 1 -> out batch 1
        if n_inputs > 1:
            v1 = tl.load(x1_ptr + in_off, mask=mask, other=0.0)
            b1 = rows * cols
            tl.store(out_ptr + b1 + in_off, tl.math.tanh(v1), mask=mask)

        # input 2 -> out batch 2
        if n_inputs > 2:
            v2 = tl.load(x2_ptr + in_off, mask=mask, other=0.0)
            b2 = 2 * rows * cols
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
        # pad input pointers with out pointer as a dummy for unused slots
        ptrs = list(inputs)
        while len(ptrs) < 3:
            ptrs.append(out)
        _stack_tanh_kernel[grid](
            out,
            ptrs[0],
            ptrs[1],
            ptrs[2],
            n,
            rows,
            cols,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
