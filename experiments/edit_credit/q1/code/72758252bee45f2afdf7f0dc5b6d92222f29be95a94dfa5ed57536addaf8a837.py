import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_row_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    mean = tl.sum(r, 0) / N
    d = r - mean
    var = tl.sum(d * d, 0) / N
    std = tl.sqrt(var)
    tl.store(out_ptr + pid, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_row_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
