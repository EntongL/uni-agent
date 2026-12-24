import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # deg2rad: x * pi / 180
    y = x * (3.141592653589793 / 180.0)
    y = tl.maximum(y, 0.0)  # ReLU
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = ((N + BLOCK - 1) // BLOCK,)
        _deg2rad_relu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
