import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,  # M=batch_size, N=input_features
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_off = k_start + tl.arange(0, BK)
        # x is [M, N] row-major: x[m, k]
        x_tile = tl.load(
            x_ptr + m_off[:, None] * N + k_off[None, :],
            mask=m_mask[:, None], other=0.0,
        )
        # W is [N, N] row-major (out_features x in_features)
        # y = x @ W^T + b
        n_off = n_start + tl.arange(0, BN)
        w_tile = tl.load(
            w_ptr + n_off[:, None] * N + k_off[None, :],
        )
        # Use ieee precision for full float32 accuracy
        acc += tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee")

    # add bias
    n_off = n_start + tl.arange(0, BN)
    bias = tl.load(b_ptr + n_off)
    acc += bias[None, :]

    # tanh
    t = tl.math.tanh(acc)
    # gelu (erf-based, matching F.gelu default)
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

    # store
    out_off_m = m_start + tl.arange(0, BM)
    out_off_n = n_start + tl.arange(0, BN)
    tl.store(
        out_ptr + out_off_m[:, None] * N + out_off_n[None, :],
        gelu,
        mask=m_mask[:, None],
    )


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.linear.in_features
        BM = 32
        BN = 32
        BK = 32
        grid = ( ((M + BM - 1) // BM) * (N // BN), )
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BM=BM, BN=BN, BK=BK,
        )
        return out
