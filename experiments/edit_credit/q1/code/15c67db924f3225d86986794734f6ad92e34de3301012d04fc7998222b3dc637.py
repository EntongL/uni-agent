import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, w_tile)

    out = -acc
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out.to(out_ptrs.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.weight.shape[1]),
                          device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.weight.shape[1]
        K = self.weight.shape[0]
        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = max(16, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _mm_neg_kernel[grid](x, self.weight, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return out
