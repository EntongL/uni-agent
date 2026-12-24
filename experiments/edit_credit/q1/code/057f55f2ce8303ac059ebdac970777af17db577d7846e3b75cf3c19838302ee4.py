import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    # logical_or(s[0] > 0.5, s[1] > 0.5)
    s0 = tl.where(cols == 0, s, 0.0)
    s1 = tl.where(cols == 1, s, 0.0)
    result = ((s0 > 0.5) | (s1 > 0.5)).to(tl.float32)
    scalar = tl.sum(result, axis=0)
    tl.store(out_ptr + row, scalar)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_logical_or_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
