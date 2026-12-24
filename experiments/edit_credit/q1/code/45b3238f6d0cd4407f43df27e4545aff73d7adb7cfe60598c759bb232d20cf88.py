import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu_logsumexp_kernel(X, Out, N, alpha, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    # elu: x if x > 0 else alpha * (exp(x) - 1)
    elu_x = tl.where(x > 0, x, alpha * (tl.exp(x) - 1))
    # logsumexp along dim 1
    m = tl.max(elu_x)
    out = m + tl.log(tl.sum(tl.exp(elu_x - m)))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, elu_alpha):
        super().__init__()
        self.elu_alpha = elu_alpha

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        BLOCK_N = triton.next_power_of_2(n)
        _elu_logsumexp_kernel[(x.shape[0],)](x, out, n, self.elu_alpha, BLOCK_N=BLOCK_N)
        return out
