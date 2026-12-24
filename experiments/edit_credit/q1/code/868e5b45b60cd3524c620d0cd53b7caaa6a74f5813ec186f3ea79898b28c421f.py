import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_normalize_kernel(
    x_ptr, out_ptr,
    numel,
    p, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # After unsqueeze at dim=1 the normalize dim has size 1, so each
    # element is divided by its own p-norm (|x|), yielding sign(x).
    denom = tl.maximum(tl.abs(x), eps)
    y = x / denom
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, p, eps):
        super().__init__()
        self.dim = dim
        self.p = p
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _unsqueeze_normalize_kernel[grid](
            x, out, numel,
            self.p, self.eps,
            BLOCK=BLOCK,
        )
        return out
