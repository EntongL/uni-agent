import torch
import triton
import triton.language as tl


@triton.jit
def _acos_remainder_kernel(x_ptr, out_ptr, n, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = 2*atan(sqrt((1-x)/(1+x))) for x >= 0
    #        = pi - 2*atan(sqrt((1+x)/(1-x))) for x < 0
    t_pos = tl.sqrt((1.0 - x) / (1.0 + x))
    t_neg = tl.sqrt((1.0 + x) / (1.0 - x))
    a_pos = 2.0 * tl.math.atan(t_pos)
    a_neg = 3.141592653589793 - 2.0 * tl.math.atan(t_neg)
    a = tl.where(x >= 0, a_pos, a_neg)
    # torch.remainder(a, d) = a - d * floor(a / d), d > 0
    q = tl.math.floor(a / input_size)
    r = a - input_size * q
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_remainder_kernel[grid](
            x, out, n, self.input_size, BLOCK=BLOCK
        )
        return out
