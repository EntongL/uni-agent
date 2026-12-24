import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Y, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    base = X + pid * n
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, axis=0) / n
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / n
    std = tl.sqrt(var)
    tl.store(Y + pid, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[-1]
        out = torch.empty(x.shape[0], 1, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _relu_std_kernel[(x.shape[0],)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
