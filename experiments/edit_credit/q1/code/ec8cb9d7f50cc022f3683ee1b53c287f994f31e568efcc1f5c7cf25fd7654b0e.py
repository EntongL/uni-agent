import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_partial_kernel(x_ptr, partial_ptr, n_elements, p, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    absx = tl.abs(x)
    powered = tl.exp2(p * tl.log2(absx + 1e-30))
    tl.store(partial_ptr + pid, tl.sum(powered))


@triton.jit
def _acos(x):
    # x in [-1, 1]. Compute acos via Newton refinement on cos(theta)=x.
    t = (x + 1.0) * 0.5
    theta = 3.141592653589793 * (1.0 - t)
    for _ in tl.static_range(4):
        c = tl.cos(theta)
        s = tl.sin(theta)
        theta = theta - (c - x) / (-s)
    return theta


@triton.jit
def _normalize_acos_kernel(x_ptr, partial_ptr, out_ptr, n_elements, n_partials, p, BLOCK: tl.constexpr):
    # compute global norm from partials
    poffs = tl.arange(0, BLOCK)
    pmask = poffs < n_partials
    partials = tl.load(partial_ptr + poffs, mask=pmask, other=0.0)
    total = tl.sum(partials)
    norm = tl.exp2((1.0 / p) * tl.log2(total))

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    normalized = x / norm
    normalized = tl.minimum(tl.maximum(normalized, -1.0), 1.0)
    result = _acos(normalized)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK)
        partials = torch.empty(n_blocks, device=x.device, dtype=torch.float32)
        _norm_partial_kernel[(n_blocks,)](x, partials, n_elements, self.p, BLOCK=BLOCK)
        _normalize_acos_kernel[(n_blocks,)](x, partials, out, n_elements, n_blocks, self.p, BLOCK=BLOCK)
        return out
