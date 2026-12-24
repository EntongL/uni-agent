import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    row_base = pid * 16
    x_base = X + row_base * N
    o_base = Out + row_base * N
    for i in tl.static_range(16):
        r = row_base + i
        if r < M:
            x = tl.load(x_base + offs, mask=mask, other=float("-inf"))
            m = tl.max(x, axis=0)
            e = tl.exp(x - m)
            s = tl.sum(e, axis=0)
            p = e / s
            out = tl.exp(p)
            tl.store(o_base + offs, out, mask=mask)
        x_base += N
        o_base += N


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(M, 16),)
        _softmax_exp_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
