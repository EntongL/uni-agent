import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_probe_kernel(
    x_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sgn = tl.where(x > 0.0, 1.0, tl.where(x < 0.0, -1.0, 0.0))
    tl.store(out_ptr + offs, sgn, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _sign_probe_kernel[(numel // BLOCK_SIZE,)](
            x, out, numel, BLOCK_SIZE,
        )
        return out
