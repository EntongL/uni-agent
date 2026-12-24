import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_stack_kernel(
    in_ptr,
    out_ptr,
    n_ptrs,
    elem_count,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total = n_ptrs * elem_count
    for start in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        k = offs // elem_count
        j = offs % elem_count
        val = tl.load(in_ptr + offs, mask=mask, other=0.0)
        res = tl.math.tanh(val)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, *inputs):
        x = torch.stack(inputs, dim=0)
        out = torch.empty_like(x)
        n_ptrs = x.shape[0]
        elem_count = x.shape[1] * x.shape[2]
        BLOCK = 1024
        grid = (256,)
        _tanh_stack_kernel[grid](
            x,
            out,
            n_ptrs,
            elem_count,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
