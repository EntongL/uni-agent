import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # isinf via IEEE property: v is infinite iff (v - v) is NaN and (v == v).
    # inf-inf = NaN (and inf==inf True); nan-nan = NaN but nan==nan False; finite-finite = 0.
    diff = x - x
    is_nan = diff != diff
    isinf = is_nan & (x == x)
    val = isinf.to(tl.float32) / 2.0
    tl.store(OUT_ptr + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_div_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
