import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_acos_kernel(x_ptr, out_ptr, n_elements, p, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # p is a power of 2 (2.0); compute ||x||_p = (sum |x|^p)^(1/p)
    absx = tl.abs(x)
    powered = tl.exp2(p * tl.log2(absx + 1e-30))
    norm = tl.exp2((1.0 / p) * tl.log2(tl.sum(powered)))
    normalized = x / norm
    # clamp to [-1, 1] for acos domain
    normalized = tl.minimum(tl.maximum(normalized, -1.0), 1.0)
    result = tl.acos(normalized)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _normalize_acos_kernel[grid](x, out, n_elements, self.p, BLOCK=BLOCK)
        return out
