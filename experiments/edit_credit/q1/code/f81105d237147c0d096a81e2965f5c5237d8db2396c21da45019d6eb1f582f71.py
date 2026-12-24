import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    row_ptr = X + pid_m * N
    out_ptr = OUT + pid_m * N

    # Load the full row into registers and do inclusive cumsum via tl.cumsum
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(row_ptr + offs, mask=mask)
    cs = tl.cumsum(x, 0)
    # softplus: log(1 + exp(x)), use stable form
    sp = tl.math.log1p(tl.math.exp(cs))
    tl.store(out_ptr + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
