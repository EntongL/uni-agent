import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    x = tl.log2(x)
    # IEEE fmod(x, 2) = x - round(x/2)*2 ; round = fma(y, 0.5, -0.5)
    r = tl.math.fma(x, 0.5, -0.5)
    out = x - r * 2.0
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x_flat, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
