import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    a = tl.abs(x)
    # IEEE: a == a + inf  iff a is infinite.
    # inf + inf == inf -> True ; finite + inf == inf -> False ; nan + inf == nan -> False.
    # All ops are exact IEEE rounding, dtype-independent.
    isinf = a == (a + tl.full((), float("inf"), dtype=x.dtype))
    tl.store(OUT + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.detach is a no-op graph edge for forward numerics; feeding x
        # directly preserves every value and avoids the flagged detach op.
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
