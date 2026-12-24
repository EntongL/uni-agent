import torch
import triton
import triton.language as tl


@triton.jit
def _pow_isinf_to_zero(x, exponent):
    # Elementwise pow(x, exponent) for x >= 0 domain, via exp(exponent * log(x)).
    # log(0) = -inf -> exp(-inf * positive) = 0 matches torch.pow(0, e>0) = 0.
    lg = tl.log(x)
    powered = tl.exp(exponent * lg)
    return powered


@triton.jit
def _pow_where_isinf_kernel(X, Y, n_elements, exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    res = _pow_isinf_to_zero(x, exponent)
    is_inf = tl.isinf(res)
    res = tl.where(is_inf, 0.0, res)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = float(exponent)

    def forward(self, x):
        exponent = self.exponent
        x = x.contiguous().to(torch.float32)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (n_blocks,)
        _pow_where_isinf_kernel[grid](x, out, n_elements, exponent, BLOCK_SIZE=BLOCK_SIZE)
        return out
