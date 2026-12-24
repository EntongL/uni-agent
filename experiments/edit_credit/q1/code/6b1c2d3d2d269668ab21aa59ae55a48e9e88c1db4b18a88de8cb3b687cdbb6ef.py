import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x_ptr,
    out_ptr,
    N,
    dim,
    S,
    R,
    C,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid // (R * C)
    rem = pid % (R * C)
    r = rem // C
    c = rem % C

    n = tl.arange(0, BLOCK_N)
    mask_n = n < N

    # x_cat is [N, S, R, C]; element (n, s, r, c) offset:
    #   n*(S*R*C) + s*(R*C) + r*C + c
    base = s * (R * C) + r * C + c
    x = tl.load(x_ptr + n * (S * R * C) + base, mask=mask_n, other=float("-inf"))

    # log_softmax over the N (stacked) axis
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(denom)

    # out is [S, R, C, N]; element (s, r, c, n) offset:
    #   s*(R*C*N) + r*(C*N) + c*N + n
    obase = s * (R * C * N) + r * (C * N) + c * N
    tl.store(out_ptr + obase + n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        N = x[0].shape[0]
        S = x[0].shape[1]
        R = x[0].shape[2]
        C = x[0].shape[3]

        x_cat = torch.cat(x, dim=0)
        out = torch.empty((S, R, C, N), dtype=x_cat.dtype, device=x_cat.device)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (S * R * C,)
        _stack_log_softmax_kernel[grid](
            x_cat, out, N, dim, S, R, C,
            BLOCK_N=BLOCK_N,
        )
        return out
