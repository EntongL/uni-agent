import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_flip_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output index (i, j) corresponds to input (M-1-i, N-1-j)
    i = pid // N
    j = pid % N
    src_i = M - 1 - i
    src_j = N - 1 - j
    val = tl.load(x_ptr + src_i * N + src_j)
    tl.store(out_ptr + i * N + j, tl.floor(val))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        grid = (M * N,)
        _floor_flip_kernel[grid](x, out, M, N, BLOCK=1)
        return out
