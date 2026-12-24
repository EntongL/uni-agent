import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, Out,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    m_mask = rm < M
    n_mask = rn < N
    m_mask_2d = m_mask[:, None]
    n_mask_2d = n_mask[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_base = X + b * M * K + rm[:, None] * K
    y_base = Y + b * K * N + rn[None, :]

    for k0 in tl.range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        k_mask = rk < K
        k_mask_m = m_mask_2d & k_mask[None, :]
        k_mask_n = n_mask_2d & k_mask[:, None]

        xa = tl.load(x_base + rk[None, :], mask=k_mask_m, other=0.0)
        ya = tl.load(y_base + rk[:, None], mask=k_mask_n, other=0.0)
        acc += tl.sum(xa * ya, axis=1)

    out = acc * acc

    out_ptrs = Out + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out.to(Out.dtype.element_ty),
             mask=m_mask_2d & n_mask_2d)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(_next_pow2(M), 32)
        BN = min(_next_pow2(N), 32)
        BK = min(_next_pow2(K), 32)

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_square_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
