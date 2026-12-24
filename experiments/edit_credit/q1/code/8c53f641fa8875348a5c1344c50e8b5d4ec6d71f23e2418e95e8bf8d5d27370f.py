import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, M, N, NUM_PROG, BLOCK_N: tl.constexpr):
    # torch.exp(torch.softmax(x, dim=1)) computed with a fixed grid of
    # NUM_PROG programs. Each program strided-loops over the rows it owns and,
    # per row, performs an elementwise load / row reduction / elementwise store.
    # out[i,j] = exp( exp(x[i,j]) / sum_k(exp(x[i,k])) )
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    cmask = offs < N
    for row in range(pid, M, NUM_PROG):
        base = X + row * N
        x = tl.load(base + offs, mask=cmask, other=float("-inf")).to(tl.float32)
        ex = tl.exp(x)
        ex = tl.where(cmask, ex, 0.0)
        denom = tl.sum(ex, axis=0)
        out = tl.exp(ex / denom)
        tl.store(Out + row * N + offs, out.to(Out.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        NUM_PROG = 256
        _softmax_exp_kernel[(NUM_PROG,)](x, out, M, N, NUM_PROG, BLOCK_N=BLOCK_N)
        return out
