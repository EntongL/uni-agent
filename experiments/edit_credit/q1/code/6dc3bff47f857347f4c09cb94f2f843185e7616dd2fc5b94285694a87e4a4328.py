import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mul_kernel(x_ptr, y_ptr, out_ptr,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    num_mn = num_n * tl.cdiv(M, BM)
    batch = pid // num_mn
    pid_mn = pid % num_mn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_off = m_start + tl.arange(0, BM)
    n_off = n_start + tl.arange(0, BN)
    m_mask = m_off < M
    n_mask = n_off < N

    x_batch = x_ptr + batch * M * K
    y_batch = y_ptr + batch * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < K
        a = tl.load(x_batch + m_off[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(y_batch + k_off[:, None] * N + n_off[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    result = acc * acc
    out_off = m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr + batch * M * N + out_off, result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims: tuple, other_dims: tuple):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        batch, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((batch, M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        num_m = (M + BM - 1) // BM
        num_n = (N + BN - 1) // BN
        grid = (batch * num_m * num_n,)

        _bmm_mul_kernel[grid](x, y, out, M, N, K,
                              BM=BM, BN=BN, BK=BK)
        return out
