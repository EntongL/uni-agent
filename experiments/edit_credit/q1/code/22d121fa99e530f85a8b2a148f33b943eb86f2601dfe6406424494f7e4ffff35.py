import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_trunc_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus: log(1 + exp(x))
        sp = tl.log(1.0 + tl.exp(x))
        # tanh
        e = tl.exp(2.0 * sp)
        tanh_sp = (e - 1.0) / (e + 1.0)
        y = x * tanh_sp
        # trunc toward zero
        out = y.to(tl.int32).to(tl.float32)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _mish_trunc_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out
