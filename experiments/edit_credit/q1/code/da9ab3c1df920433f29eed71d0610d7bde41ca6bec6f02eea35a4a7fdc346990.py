import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    # softmax along dim 1
    m = tl.max(sp, axis=0)
    e = tl.exp(sp - m)
    denom = tl.sum(e, axis=0)
    result = e / denom
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _softplus_softmax_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
