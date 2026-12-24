import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_bmm_kernel(x_ptr, y_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    num_m = tl.cdiv(M, BM)
    pid_b = pid // (num_m * num_n)
    pid_in = pid % (num_m * num_n)
    pid_m = pid_in // num_n
    pid_n = pid_in % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N
    out_base = out_ptr + pid_b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        a_ptrs = x_base + (offs_m[:, None] * K + k_offs[None, :])
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # torch.fmod(x, 1): result has sign of x, magnitude < 1
        trunc = tl.where(a >= 0, tl.floor(a), tl.ceil(a))
        a = a - trunc
        b_ptrs = y_base + (k_offs[:, None] * N + offs_n[None, :])
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    out_ptrs = out_base + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _fmod_bmm(x, y):
    batch, M, K = x.shape
    N = y.shape[2]
    out = torch.empty((batch, M, N), device=x.device, dtype=torch.float32)
    BM = 16
    BN = 16
    BK = 16
    grid = (batch * ((M + BM - 1) // BM) * ((N + BN - 1) // BN),)
    _fmod_bmm_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _fmod_bmm(x, y)
