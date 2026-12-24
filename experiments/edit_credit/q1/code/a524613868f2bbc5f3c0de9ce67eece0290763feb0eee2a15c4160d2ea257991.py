import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  in_features, out_features,
                                  BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    # x is (batch, in_features), w is (out_features, in_features)
    # result = x @ w.T + b
    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)

    # Load x tile: (BM, in_features) in chunks
    # w tile: (BN, in_features) in chunks
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, 64):
        k_off = k + tl.arange(0, 64)
        x_tile = tl.load(x_ptr + m_off[:, None] * in_features + k_off[None, :],
                         mask=m_off[:, None] < 64, other=0.0)
        # w is (out_features, in_features), we need w[n, k]
        w_tile = tl.load(w_ptr + n_off[:, None] * in_features + k_off[None, :],
                         mask=n_off[:, None] < out_features, other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add bias
    b_val = tl.load(b_ptr + n_off, mask=n_off < out_features, other=0.0)
    acc += b_val[None, :]

    # ELU: x if x > 0 else exp(x) - 1
    acc = tl.where(acc > 0, acc, tl.exp(acc) - 1)

    # Hardshrink with default lambda=0.5: x if |x| > 0.5 else 0
    acc = tl.where(tl.abs(acc) > 0.5, acc, 0.0)

    # Store
    out_mask = (m_off[:, None] < 64) & (n_off[None, :] < out_features)
    tl.store(out_ptr + m_off[:, None] * out_features + n_off[None, :], acc,
             mask=out_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BM = _next_pow2(x.shape[0])
        BN = 64
        grid = ((x.shape[0] // BM) * (self.out_features // BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN,
        )
        return out
