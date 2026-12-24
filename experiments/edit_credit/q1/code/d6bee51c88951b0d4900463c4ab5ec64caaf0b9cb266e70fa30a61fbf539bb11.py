import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    # Computes torch.exp(torch.softmax(x, dim=1)) row-wise.
    # softmax(x)[i,j] = exp(x[i,j]) / sum_k(exp(x[i,k]))
    # out[i,j] = exp( exp(x[i,j]) / sum_k(exp(x[i,k])) )
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf")).to(tl.float32)
    ex = tl.exp(x)
    ex = tl.where(mask, ex, 0.0)
    denom = tl.sum(ex, axis=0)
    softmax_val = ex / denom
    out = tl.exp(softmax_val)
    tl.store(Out + row * N + offs, out.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _softmax_exp_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
