import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  M, N,
                                  BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    # rows for this m-tile
    rows = pid_m * BM + tl.arange(0, BM)
    row_mask = rows < M

    # load x tile (BM x N) - full N since in_features == out_features == 128
    # apply tanh then hardswish
    x = tl.load(x_ptr + rows[:, None] * N + tl.arange(0, N)[None, :],
                mask=row_mask[:, None], other=0.0)
    # tanh
    x = tl.math.tanh(x)
    # hardswish: x * relu6(x + 3) / 6
    x = x * tl.maximum(tl.minimum(x + 3, 6), 0) / 6

    # load weight tile (BN x N) - w is (N, N), out = act @ w.T + b
    cols = pid_n * BN + tl.arange(0, BN)
    w = tl.load(w_ptr + cols[:, None] * N + tl.arange(0, N)[None, :])
    # result = act (BM x N) @ w.T (N x BN) = sum over N
    result = tl.dot(x, tl.trans(w))

    # load bias
    b = tl.load(b_ptr + cols)
    result += b[None, :]

    # store
    out_ptr + rows[:, None] * N + cols[None, :]
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        # Match reference: linear has weight (in_features, in_features) and bias
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.in_features),
                          device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.in_features
        BM = 64
        BN = 64
        grid = ((M // BM) * (N // BN),)
        _tanh_hardswish_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BM=BM, BN=BN,
        )
        return out
