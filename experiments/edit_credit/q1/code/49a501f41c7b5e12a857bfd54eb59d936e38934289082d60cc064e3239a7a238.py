import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_isinf_kernel(X_DIV, OUT,
                      n_elements,
                      divisor,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_DIV + offsets, mask=mask)
    result = x / divisor
    is_inf = tl.isinf(result)
    tl.store(OUT + offsets, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isinf_kernel[grid](
            x_flat, out,
            n_elements,
            self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x_shape)
