import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_max_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh via exp2: tanh(x) = 1 - 2/(exp(2x)+1)
    e = tl.exp(2.0 * x)
    tanh_x = 1.0 - 2.0 / (e + 1.0)
    res = tl.maximum(tanh_x, 0.5)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_max_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
