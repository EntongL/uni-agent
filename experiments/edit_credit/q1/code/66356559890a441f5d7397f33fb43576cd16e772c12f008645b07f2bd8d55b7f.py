import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_prod_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row of length N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    prod = tl.prod(x, axis=0)
    tl.store(Out + pid, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n = shape[1]
        out = torch.empty((shape[0], 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        _relu_prod_kernel[(shape[0],)](x, out, n, BLOCK=BLOCK)
        return out
