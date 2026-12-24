import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr,
                             BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BN)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)
    m_mask = m_offsets < M
    n_mask = n_offsets < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(N, BK)):
        k_offsets = k * BK + tl.arange(0, BK)
        k_mask = k_offsets < N
        x_chunk = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :],
                          mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_chunk = tl.load(w_ptr + n_offsets[:, None] * N + k_offsets[None, :],
                          mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_chunk, tl.trans(w_chunk), input_precision="ieee")

    bias = tl.load(b_ptr + n_offsets, mask=n_mask, other=0.0)
    result = acc + bias[None, :]

    result = tl.math.tanh(result)
    result = result * 0.5 * (1 + tl.math.erf(result / tl.sqrt(2.0)))

    tl.store(out_ptr + m_offsets[:, None] * N + n_offsets[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BM = 32
        BN = 32
        BK = 64
        grid = (((M + BM - 1) // BM) * ((N + BN - 1) // BN),)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BM=BM, BN=BN, BK=BK,
        )
        return out
