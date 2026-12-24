import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc_mish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus(x) = log1p(exp(x))
        sp = tl.log(1.0 + tl.exp(x))
        # tanh(sp) = 2*sigmoid(2*sp) - 1
        t = 2.0 * tl.sigmoid(2.0 * sp) - 1.0
        y = x * t
        # trunc toward zero
        y = tl.where(y < 0, tl.ceil(y), tl.floor(y))
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        _trunc_mish_kernel[grid](x, out, n_elements, BLOCK=1024, num_warps=4)
        return out
