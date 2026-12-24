import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(X, W, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Computes OUT = -(X @ W)
    # X: (M, K), W: (K, N), OUT: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        w_ptrs = W + rk[:, None] * N + rn[None, :]
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, w, acc)

    acc = -acc
    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def _block_size(n):
    # power-of-two tile size, always >= 16 (required by tl.dot) and <= 64
    b = triton.next_power_of_2(n)
    if b < 16:
        b = 16
    if b > 64:
        b = 64
    return b


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = weight.shape[1]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = _block_size(M)
        BN = _block_size(N)
        BK = _block_size(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_neg_kernel[grid](x, weight, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return out
