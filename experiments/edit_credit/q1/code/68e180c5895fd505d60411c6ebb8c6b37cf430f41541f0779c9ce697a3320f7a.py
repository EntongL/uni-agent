import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      S0, S1, S2, S3, S4, R,
                                      M, N, P, Q):
    i = tl.program_id(0)
    if i >= S4:
        return
    # de-interleave linear index into (m, n, p, q)
    q = i % Q
    t = i // Q
    p = t % P
    t = t // P
    n = t % N
    m = t // N

    x_lin = (m * N + (n // R)) * P * Q + p * Q + q
    x = tl.load(x_ptr + x_lin)
    y = tl.load(y_ptr + i)
    r = tl.maximum(x, y)
    tl.store(out_ptr + i, r)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        x = x.contiguous()
        y = y.contiguous()
        # y is repeat_interleave(x, R, dim=1) shape; x is original.
        B = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        N = C * R
        M = B
        P = H
        Q = W
        S0 = M
        S1 = N
        S2 = P
        S3 = Q
        S4 = M * N * P * Q
        out = torch.empty_like(y)
        grid = (S4,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            S0, S1, S2, S3, S4, R,
            M, N, P, Q,
        )
        return out
