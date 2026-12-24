import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xf = x.to(tl.float64)
    s1 = tl.sum(xf)
    s2 = tl.sum(xf * xf)

    s1_tot = tl.atomic_add(out_ptr, s1)
    s2_tot = tl.atomic_add(out_ptr + 1, s2)

    done = tl.atomic_add(out_ptr + 2, 1)
    if done == tl.num_programs(0) - 1:
        n = N.to(tl.float64)
        mean = s1_tot / n
        var = (s2_tot / n) - (mean * mean)
        if var < 0.0:
            var = 0.0
        std = tl.sqrt(var)
        res = std != 0.0
        tl.store(out_ptr + 3, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dev = x.device
        N = x.numel()
        x = x.contiguous()
        out = torch.empty(4, dtype=torch.float64, device=dev)
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = False
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _std_all_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out[3].to(torch.bool)
