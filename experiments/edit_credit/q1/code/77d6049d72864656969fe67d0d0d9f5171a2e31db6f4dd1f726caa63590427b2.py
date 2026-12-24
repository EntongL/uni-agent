import torch
import triton
import triton.language as tl


@triton.jit
def _log2_maximum_kernel(X_PTR, OUT_PTR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    log2_x = tl.log2(x)
    res = tl.maximum(log2_x, 0.0)
    tl.store(OUT_PTR + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_maximum_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x_shape)
