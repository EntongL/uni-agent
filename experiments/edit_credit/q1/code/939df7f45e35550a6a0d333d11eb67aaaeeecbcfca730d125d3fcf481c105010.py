import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(X, W, Out, M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M, K), W: (K, N), Out: (M, N) = -(X @ W)
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_idx = m_start + tl.arange(0, BLOCK_M)
    k_idx = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        a = tl.load(X + (m_idx[:, None]) * K + (k + k_idx)[None, :])
        b = tl.load(W + (k + k_idx)[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :])
        acc += tl.dot(a, b)

    out_val = -acc
    tl.store(Out + m_idx[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :], out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        out = torch.empty(x.shape[0], self.weight.shape[1], dtype=torch.float32, device=x.device)
        M, K = x.shape
        N = self.weight.shape[1]
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _mm_neg_kernel[grid](x, self.weight, out, M, N, K,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
