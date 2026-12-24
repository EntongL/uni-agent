import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_triu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    y = tl.math.tanh(x)
    keep = cols >= row
    y = tl.where(keep, y, 0.0)
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = triton.next_power_of_2(N)
        _tanh_triu_kernel[(N,)](x, out, N, BLOCK=BLOCK)
        return out
