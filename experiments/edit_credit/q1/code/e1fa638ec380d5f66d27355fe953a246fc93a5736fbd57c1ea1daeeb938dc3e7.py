import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_round_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(x_ptr + pid * N + offs_n, mask=mask_n, other=0.0)
    y = tl.load(y_ptr + pid * N + offs_n, mask=mask_n, other=0.0)
    num = tl.sum(x * y)
    den = tl.sqrt(tl.sum(x * x)) * tl.sqrt(tl.sum(y * y))
    result = num / den
    result = tl.where(den == 0, 0.0, result)
    result = tl.where(result >= 0, tl.floor(result + 0.5), tl.ceil(result - 0.5))
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x, y):
        shape = x.shape
        M = shape[0]
        N = shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _cosine_round_kernel[grid](x, y, out, M, N, BLOCK_N=BLOCK_N)
        return out
