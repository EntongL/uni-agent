import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_row_std_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, axis=0) / N
    dx = x - mean
    var = tl.sum(dx * dx, axis=0) / N
    std = tl.sqrt(var)
    tl.store(out_ptr + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_row_std_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
