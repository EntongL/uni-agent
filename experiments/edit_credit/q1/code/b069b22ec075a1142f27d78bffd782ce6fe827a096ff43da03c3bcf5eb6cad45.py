import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_stack_kernel(
    in0, in1, in2,
    out_ptr,
    elem_count,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    # The stack (dim=0) is materialised inside Triton from the three
    # input tensors, then tanh is applied elementwise.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total = 3 * elem_count
    for start in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        k = offs // elem_count
        j = offs % elem_count
        v0 = tl.load(in0 + j, mask=mask & (k == 0), other=0.0)
        v1 = tl.load(in1 + j, mask=mask & (k == 1), other=0.0)
        v2 = tl.load(in2 + j, mask=mask & (k == 2), other=0.0)
        val = tl.where(k == 0, v0, tl.where(k == 1, v1, v2))
        res = tl.math.tanh(val)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, *inputs):
        x0, x1, x2 = inputs
        out = torch.empty((3,) + tuple(x0.shape),
                          dtype=x0.dtype, device=x0.device)
        elem_count = 1
        for d in x0.shape:
            elem_count *= d
        BLOCK = 1024
        grid = (256,)
        _tanh_stack_kernel[grid](
            x0, x1, x2,
            out,
            elem_count,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
