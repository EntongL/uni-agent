import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + row * N + offs, mask=offs < N, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = e / s
    result = tl.isinf(p)
    tl.store(out_ptr + row * N + offs, result, mask=offs < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_isinf_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
