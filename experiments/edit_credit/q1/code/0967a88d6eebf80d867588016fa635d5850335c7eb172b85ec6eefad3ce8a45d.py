import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    vals = tl.load(x_ptr + offs * (N + 1), mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(x.shape[0], -1)
        M = min(x2.shape[0], x2.shape[1])
        N = x2.shape[1]
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(M)
        _diag_kernel[(1,)](x2, out, N, M, BLOCK=BLOCK)
        return out
