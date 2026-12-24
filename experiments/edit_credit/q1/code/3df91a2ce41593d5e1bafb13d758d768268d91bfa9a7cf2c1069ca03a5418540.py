import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_bmm_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    batch = pid // num_n
    n_idx = pid % num_n

    x_base = x_ptr + batch * M * K
    y_base = y_ptr + batch * K * N
    out_base = out_ptr + batch * M * N

    m_start = 0
    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    n_start = n_idx * BN
    n_off = n_start + tl.arange(0, BN)
    n_mask = n_off < N

    acc = tl.zeros((BM, BN), dtype=out_ptr.dtype.element_type)
    for k_start in range(0, K, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < K
        x_val = tl.load(x_base + m_off[:, None] * K + k_off[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0)
        x_val = tl.math.tanh(x_val)
        y_val = tl.load(y_base + k_off[:, None] * N + n_off[None, :], mask=k_mask[:, None] & n_mask[None, :], other=0)
        acc += tl.dot(x_val, y_val)

    tl.store(out_base + m_off[:, None] * N + n_off[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

    def forward(self, x, y):
        batch, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((batch, M, N), dtype=x.dtype, device=x.device)
        BM = 64
        BN = 32
        BK = 32
        num_n = triton.cdiv(N, BN)
        grid = (batch * num_n,)
        _tanh_bmm_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
