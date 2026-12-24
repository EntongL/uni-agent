import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_and_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    # f(x) = x * erf(x/sqrt(2)) = 2 * sum_{k=0}^{N} (-1)^k x^(2k+1) / (k! (2k+1) sqrt(pi))
    # odd function => sign(f) == sign(x); gelu sign differs from x only at x == 0.
    absx = tl.abs(x)
    x2 = absx * absx
    # Horner evaluation of the erf series coefficients
    # p(x2) = sum_{k=0}^{6} c_k x2^k, c_k = (-1)^k / (k! (2k+1) sqrt(pi))
    c0 = 1.1283791670955125739
    c1 = -0.39894228040143267794
    c2 = 0.13298076013381089265
    c3 = -0.044326920044603630883
    c4 = 0.014775640014867876961
    c5 = -0.0049252133382892923204
    c6 = 0.0016417377794297641068
    poly = c6
    poly = poly * x2 + c5
    poly = poly * x2 + c4
    poly = poly * x2 + c3
    poly = poly * x2 + c2
    poly = poly * x2 + c1
    poly = poly * x2 + c0
    f = absx * poly  # == abs(x) * erf(abs(x)/sqrt(2))
    # reconstruct signed value: sign(x) * f
    neg = x < 0
    fs = tl.where(neg, -f, f)
    gelu = 0.5 * (x + fs)
    result = (gelu != 0) & (y != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
