import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod(x, d):
    # torch.fmod is truncation toward zero: x - d * trunc(x / d)
    q = tl.where(x >= 0, tl.floor(x / d), tl.ceil(x / d))
    return x - d * q


@triton.jit
def _fmod_glu_kernel(x_ptr, out_ptr, divisor, N, half, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half
    a = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + row * N + half + offs, mask=mask, other=0.0)
    a = _fmod(a, divisor)
    b = _fmod(b, divisor)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + row * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, divisor):
        super().__init__()
        self.divisor = divisor
        self.hidden_size = hidden_size

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        half = N // 2
        out = torch.empty((rows, half), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (rows, triton.cdiv(half, BLOCK))
        _fmod_glu_kernel[grid](x, out, self.divisor, N, half, BLOCK=BLOCK)
        return out
