import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    rows = pid_m * BM + tl.arange(0, BM)
    row_mask = rows < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        x_block = tl.load(x_ptr + rows[:, None] * K + cols[None, :],
                          mask=row_mask[:, None], other=0.0)
        # apply tanh
        t = tl.math.tanh(x_block)
        # apply hardswish: x * relu6(x + 3) / 6
        h = t * tl.minimum(tl.maximum(t + 3, 0), 6) / 6
        # load W block: W is (N, K), we need (BN, BK)
        w_rows = pid_n * BN + tl.arange(0, BN)
        w_block = tl.load(w_ptr + w_rows[:, None] * K + cols[None, :],
                          mask=(w_rows < N)[:, None], other=0.0)
        # acc += h @ w_block.T  => (BM,BK) @ (BK,BN)
        acc += tl.dot(h, tl.trans(w_block))

    # add bias
    bias_rows = pid_n * BN + tl.arange(0, BN)
    bias = tl.load(bias_ptr + bias_rows,
                   mask=(bias_rows < N), other=0.0)
    acc += bias[None, :]

    # store
    out_cols = pid_n * BN + tl.arange(0, BN)
    tl.store(out_ptr + rows[:, None] * N + out_cols[None, :], acc,
             mask=row_mask[:, None] & (out_cols < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32
        grid = ((M // BM) * (N // BN),)

        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K,
                            BM=BM, BN=BN, BK=BK,
                            num_warps=4)
        return out
