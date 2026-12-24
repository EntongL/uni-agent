import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_col_kernel(X, Out, M, N, M_P2: tl.constexpr):
    col = tl.program_id(0)
    acc = 1.0
    for k in tl.static_range(M_P2):
        mk = k < M
        val = tl.load(X + k * N + col, mask=mk, other=1.0)
        acc = acc * val
        tl.store(Out + k * N + col, acc, mask=mk)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 1:
            M = x.shape[0]
            M_P2 = triton.next_power_of_2(max(M, 1))
            _cumprod_dim0_col_kernel[(1,)](x, out, M, 1, M_P2)
        else:
            M, N = x.shape[0], x.shape[1]
            M_P2 = triton.next_power_of_2(max(M, 1))
            _cumprod_dim0_col_kernel[(N,)](x, out, M, N, M_P2)
        return out
