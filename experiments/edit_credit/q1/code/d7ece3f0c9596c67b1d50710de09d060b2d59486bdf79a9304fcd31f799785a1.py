import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Build a dtype-matched infinity constant via IEEE 1.0 / 0.0 -> +inf
    one = tl.full((), 1.0, x.dtype)
    zero = tl.full((), 0.0, x.dtype)
    inf_val = one / zero
    # x is infinite iff x == +inf or x == -inf (nan compares false to both)
    is_inf = (x == inf_val) | (x == -inf_val)
    tl.store(OUT + offsets, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_detached = torch.detach(x)
        orig_shape = x_detached.shape
        x_flat = x_detached.contiguous().view(-1)
        n_elements = x_flat.numel()

        out = torch.empty(n_elements, device=x_detached.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(orig_shape)
