import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # asin(x) = x * sum_{k>=0} c_k * (x^2)^k,  c_k = binom(2k,k)/((2k+1)4^k)
    t = x * x
    c0 = 0.0
    c1 = 0.5
    c2 = 0.041666666666666664
    c3 = 0.0026041666666666665
    c4 = 0.00018626760563380284
    c5 = 0.000015893818840188767
    c6 = 0.0000014851332563918963
    c7 = 0.00000015142083333333333
    c8 = 0.000000016300000000000000
    c9 = 0.0000000018125000000000000
    c10 = 0.00000000020600000000000000
    p = c10
    p = p * t + c9
    p = p * t + c8
    p = p * t + c7
    p = p * t + c6
    p = p * t + c5
    p = p * t + c4
    p = p * t + c3
    p = p * t + c2
    p = p * t + c1
    p = p * t + c0
    asin_x = x * p
    acos_x = 1.5707963267948966 - asin_x
    y_out = tl.log2(acos_x)
    tl.store(out_ptr + offs, y_out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_log2_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
