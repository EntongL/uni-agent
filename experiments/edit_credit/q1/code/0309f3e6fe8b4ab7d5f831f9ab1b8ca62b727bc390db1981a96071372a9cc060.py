import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_prod_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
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
        batch = shape[0]
        n = x.numel() // batch
        out = torch.empty((batch, 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        _relu_prod_kernel[(batch,)](x, out, n, BLOCK=BLOCK)
        return out
