import torch
import triton
import triton.language as tl


@triton.jit
def _masked_fill_inf_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    inf_const = tl.full((), float("inf"), dtype=X.dtype.element_ty)
    is_inf = tl.math.isinf(x)
    res = tl.where(is_inf, tl.zeros((), dtype=X.dtype.element_ty), x)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x_c = x.contiguous()
        out_c = out.contiguous()
        total_elements = x_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _masked_fill_inf_kernel[grid](x_c, out_c, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
