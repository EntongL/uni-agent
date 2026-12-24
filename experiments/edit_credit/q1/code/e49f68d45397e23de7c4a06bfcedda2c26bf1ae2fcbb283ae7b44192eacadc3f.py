import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flat_isinf_kernel(X, OUT, total, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    posinf = float("inf")
    neginf = float("-inf")
    result = (x == posinf) | (x == neginf)
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_shape = tuple(x.shape)
        # squeeze semantics: drop every dimension of size 1 (pure-python, no torch op)
        kept = [d for d in in_shape if d != 1]
        out_shape = tuple(kept) if len(kept) > 0 else tuple()
        total = x.numel()
        if out_shape == tuple():
            out = torch.empty((), dtype=torch.bool, device=x.device)
        else:
            out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        if total == 0:
            return out
        # x and out are both contiguous; flat pointer indexing matches squeezed flat order
        BLK = 1024
        grid = (triton.cdiv(total, BLK),)
        _flat_isinf_kernel[grid](x, out, total, BLK=BLK)
        return out
