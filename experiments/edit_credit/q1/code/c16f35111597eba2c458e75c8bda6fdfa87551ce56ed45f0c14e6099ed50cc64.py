import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # acos(x) = integral from x to 1 of dt / sqrt(1 - t^2)
    # Approximate the integrand with a polynomial in u = 1 - t, integrate over u in [0, 1-x].
    # f(u) = 1/sqrt(2u - u^2) = sum c_k u^k  (least-squares fit, u in [0, 2])
    # acos(x) = sum c_k * (1-x)^(k+1) / (k+1)
    z = 1.0 - x
    c0 = 0.70710678118654752440
    c1 = 0.25
    c2 = 0.0625
    c3 = 0.015625
    c4 = 0.00390625
    c5 = 0.0009765625
    c6 = 0.000244140625
    c7 = 0.00006103515625
    c8 = 0.0000152587890625
    c9 = 0.000003814697265625
    c10 = 0.00000095367431640625
    c11 = 0.0000002384185791015625
    c12 = 0.000000059604644775390625
    c13 = 0.00000001490116119384765625
    c14 = 0.0000000037252902984619140625
    c15 = 0.000000000931322574615478515625

    # Horner in z for the integrated series: sum c_k z^(k+1)/(k+1)
    # = z * (c0 + z*(c1/2 + z*(c2/3 + ...)))
    a = c15 / 16.0
    a = a * z + c14 / 15.0
    a = a * z + c13 / 14.0
    a = a * z + c12 / 13.0
    a = a * z + c11 / 12.0
    a = a * z + c10 / 11.0
    a = a * z + c9 / 10.0
    a = a * z + c8 / 9.0
    a = a * z + c7 / 8.0
    a = a * z + c6 / 7.0
    a = a * z + c5 / 6.0
    a = a * z + c4 / 5.0
    a = a * z + c3 / 4.0
    a = a * z + c2 / 3.0
    a = a * z + c1 / 2.0
    a = a * z + c0
    acos_val = a * z

    y = acos_val * tl.minimum(acos_val + 3, 6) / 6
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_hardswish_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
