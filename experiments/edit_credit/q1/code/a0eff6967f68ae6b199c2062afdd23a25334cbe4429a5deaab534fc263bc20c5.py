import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_tan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.abs(x)
    # tan(x) = 2t/(1-t^2), t = tan(x/2) = (e^{ix}-e^{-ix})/(2i)
    # e^{ix} = cos x + i sin x, so t = sin x / (1 + cos x)
    # cos x = (e^{ix}+e^{-ix})/2, sin x = (e^{ix}-e^{-ix})/(2i)
    # Build e^{+ix} and e^{-ix} as complex tensors via tl.exp (real/imag parts).
    z = tl.zeros((BLOCK_SIZE,), tl.float32) + 1j * (0.5 * x)
    eip = tl.exp(z)
    eim = tl.exp(-z)
    t = (eip - eim) / (2j)
    x = (2.0 * t) / (1.0 - t * t)
    tl.store(Y + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_tan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
