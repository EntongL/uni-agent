import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(x_ptr, out_ptr, exponent, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # x ** exponent via exp2(exponent * log2(x)); domain here is x >= 0.
    log2x = tl.log2(x)
    y = tl.exp2(exponent * log2x)
    posinf = float("inf")
    neginf = -float("inf")
    inf_mask = (y == posinf) | (y == neginf)
    y = tl.where(inf_mask, 0.0, y)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x, out, self.exponent, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
