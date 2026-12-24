import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Out, N, num_params, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    # sum of exp(x - m)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    # add sum of params
    psum = 0.0
    for i in range(num_params):
        psum += tl.load(Out + i)
    tl.store(Out + row, result + psum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        # First compute the sum of params into a small buffer
        # We'll store param sum in a separate tensor and pass count
        # Actually simpler: compute logsumexp in kernel, then add param sum
        # Let's do it in one kernel: store logsumexp results, then add params.
        # Simpler approach: two-step. Compute logsumexp, then add scalar.
        BLOCK_N = triton.next_power_of_2(n_cols)
        _logsumexp_kernel[(n_rows,)](x, out, n_cols, 0, BLOCK_N=BLOCK_N)
        # add sum of params
        param_sum = sum(self.paramlist)
        out = out + param_sum
        return out
