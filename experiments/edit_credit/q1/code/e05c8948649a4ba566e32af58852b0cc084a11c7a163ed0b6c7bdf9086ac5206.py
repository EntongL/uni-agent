import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_softplus_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # softplus default: beta=1, threshold=20 -> max(x, 20) style guard
    # numerically stable: log(1 + exp(x)) but clip large x to threshold region
    xe = tl.exp(tl.minimum(x, 20.0))
    sp = tl.log(1.0 + xe)
    # apply threshold: where x > threshold, result ~ x (log1p(exp) ~ x for large x)
    # torch.nn.Softplus uses: where(beta*x > threshold, x, log1p(exp(beta*x))/beta)
    sp = tl.where(x > 20.0, x, sp)
    y = tl.sin(sp)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(total, BLOCK_SIZE)
        _sin_softplus_kernel[(nprog,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
