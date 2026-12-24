import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X_ptr, OUT_ptr, n_elements, INF_SCALAR, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    # Compare with +inf and -inf passed as scalar
    is_inf = (x == INF_SCALAR) | (x == -INF_SCALAR)
    result = is_inf.to(tl.float32) / 2.0
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty((n_elements,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        inf_val = float('inf')
        _isinf_div_kernel[grid](x_flat, out, n_elements, inf_val, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
