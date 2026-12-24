import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Y, n_elements, exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # pow(x, exponent) where exponent is a runtime scalar fp32
    res = tl.math.pow(x, exponent)
    # Replace inf with 0
    is_inf = tl.math.isinf(res)
    res = tl.where(is_inf, 0.0, res)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        exponent = self.exponent
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()

        BLOCK_SIZE = 1024
        # grid over number of tiles covering n_elements, capped safely below 65535
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        if n_blocks > 65535:
            n_blocks = 65535
        grid = (n_blocks,)
        _pow_where_isinf_kernel[grid](x, out, n_elements, exponent, BLOCK_SIZE=BLOCK_SIZE)
        return out
