import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    X, OUT,
    N, M, K,
    S0, S1, S2, S3,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per (n, m) row; the row of K values lives at stride S1.
    # N dim stride S0, M dim stride S2, K (softmax) dim stride S3.
    n = tl.program_id(0)
    m = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    base = n * S0 + m * S2
    x = tl.load(X + base + offs * S3, mask=mask, other=float("-inf"))

    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * x)
    tanh_x = (e2 - 1.0) / (e2 + 1.0)

    mx = tl.max(tanh_x, 0)
    e = tl.exp(tanh_x - mx)
    denom = tl.sum(e, 0)
    out = e / denom

    tl.store(OUT + base + offs * S3, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        S = x.stride()
        shape = x.shape
        if S[1] == 1:
            # NHWC: (N, H, W, C) contiguous, channel/softmax axis is dim 3.
            N, M, K = shape[0], shape[1] * shape[2], shape[3]
            S0, S2, S3 = S[0], S[2], S[3]
        else:
            # NCHW: (N, C, H, W) contiguous, channel/softmax axis is dim 1.
            N, M, K = shape[0], shape[2] * shape[3], shape[1]
            S0, S2, S3 = S[0], S[2], S[1]

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _tanh_softmax_kernel[(N, M)](
            x, out, N, M, K, S0, 0, S2, S3, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
