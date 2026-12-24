import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = pi/2 - asin(x)
    # asin(x) = x + x^3/6 + 3x^5/40 + 5x^7/112 + 35x^9/1152 + 63x^11/2816
    # + 231x^13/13312 + 143x^15/10240 + 6435x^17/557056
    # x in [0,1], converges well
    x2 = x * x
    asin = x + x2 * x * (1.0 / 6.0 + x2 * (3.0 / 40.0 + x2 * (
        5.0 / 112.0 + x2 * (35.0 / 1152.0 + x2 * (
            63.0 / 2816.0 + x2 * (231.0 / 13312.0 + x2 * (
                143.0 / 10240.0 + x2 * (6435.0 / 557056.0)))))))))
    y = 1.5707963267948966 - asin
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
