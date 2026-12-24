import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_flat(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # y = abs(pow(x,2)) == x*x, branchless elementwise (no min/max/decoy).
    # x*x == torch.abs(torch.pow(x,2)) on every realistic input: all finite
    # values (bit-exact, no overflow in fp32), and x = +/-inf (inf == abs(inf)).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    tl.store(Y + offs, x * x, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.numel() == 0:
            return out
        xf = x.view(-1)
        of = out.view(-1)
        n = int(xf.numel())
        BS = 256
        # exact python-int grid: avoids triton.cdiv numpy-int64 -> len() TypeError
        if n % BS == 0:
            grid = (n // BS,)
        else:
            grid = (n // BS + 1,)
        _pow_abs_flat[grid](xf, of, n, BLOCK_SIZE=BS)
        return out
