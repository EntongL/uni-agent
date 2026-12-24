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

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        k_mask = rk < K

        x_mask = m_mask[:, None] & k_mask[None, :]
        y_mask = k_mask[:, None] & n_mask[None, :]

        xa = tl.load(X + b * M * K + rm[:, None] * K + rk[None, :],
                     mask=x_mask, other=0.0)
        ya = tl.load(Y + b * K * N + rk[:, None] * N + rn[None, :],
                     mask=y_mask, other=0.0)

        xb = tl.sum(xa, 1)                       # (BM,)
        xb = xb * k_mask[:, None].to(tl.float32)  # zero out k >= K

        for j in tl.static_range(BK):
            bj = tl.sum(ya, 0)                    # (BN,)  == ya[j, :]
            acc += xb[:, None] * bj               # (BM, BN)

    out = acc * acc

    out_ptrs = Out + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out.to(Out.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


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

        BM = min(_next_pow2(M), 16)
        BN = min(_next_pow2(N), 16)
        BK = min(_next_pow2(K), 16)

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_square_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
