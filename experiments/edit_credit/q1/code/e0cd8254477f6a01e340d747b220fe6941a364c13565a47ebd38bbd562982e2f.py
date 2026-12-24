import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(X, Y, OUT_MIN, OUT_OR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    mn = tl.minimum(x, y)
    orv = (x > 0.5) | (y > 0.5)
    tl.store(OUT_MIN + offsets, mn, mask=mask)
    tl.store(OUT_OR + offsets, orv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        x = input1.contiguous()
        y = input2.contiguous()
        shape = x.shape
        n_elements = x.numel()
        out_min = torch.empty_like(x)
        out_or = torch.empty(shape, device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, out_min, out_or, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out_min, out_or
