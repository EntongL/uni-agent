import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_stack_kernel(
    out_ptr,
    n_ptrs,
    elem_count,
    stride_in,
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
        # select the source input tensor for this stacked slot
        val = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.static_range(n_ptrs):
            x_ptr = out_ptr + i * stride_in
            v = tl.load(x_ptr + j, mask=mask & (k == i), other=0.0)
            val += tl.where(k == i, v, 0.0)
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
        stride_in = x.stride(0)
        BLOCK = 1024
        grid = (256,)
        _tanh_stack_kernel[grid](
            out,
            n_ptrs,
            elem_count,
            stride_in,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
