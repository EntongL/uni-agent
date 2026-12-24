import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    x = tl.maximum(x, 0.0)
    res = (x == y).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.bool)
        numel = x.numel()
        x_flat = x.contiguous()
        y_flat = y.contiguous()
        out_flat = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_eq_kernel[grid](x_flat, y_flat, out_flat, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
