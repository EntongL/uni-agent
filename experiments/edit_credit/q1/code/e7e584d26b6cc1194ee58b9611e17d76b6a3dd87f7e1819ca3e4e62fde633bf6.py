import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add5_kernel(
    x_ptr,
    p0_ptr, p1_ptr, p2_ptr, p3_ptr, p4_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    v = tl.math.tanh(x)
    p0 = tl.load(p0_ptr)
    p1 = tl.load(p1_ptr)
    p2 = tl.load(p2_ptr)
    p3 = tl.load(p3_ptr)
    p4 = tl.load(p4_ptr)
    # sequential adds exactly matching reference loop order
    v = v + p0
    v = v + p1
    v = v + p2
    v = v + p3
    v = v + p4
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        x = x.contiguous()
        flat = x.reshape(-1)
        n = flat.numel()
        out = torch.empty_like(flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _tanh_add5_kernel[grid](
            flat,
            self.param_list[0], self.param_list[1], self.param_list[2],
            self.param_list[3], self.param_list[4],
            out,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
