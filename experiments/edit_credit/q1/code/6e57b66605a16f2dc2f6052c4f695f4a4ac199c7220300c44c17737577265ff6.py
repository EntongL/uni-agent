import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc_mish_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < n_elements
        x = tl.load(x_ptr + block, mask=mask)
        softplus = tl.log(1.0 + tl.exp(x))
        t = tl.math.tanh(softplus)
        mish = x * t
        result = tl.where(mish >= 0, tl.floor(mish), tl.ceil(mish))
        tl.store(out_ptr + block, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _trunc_mish_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
