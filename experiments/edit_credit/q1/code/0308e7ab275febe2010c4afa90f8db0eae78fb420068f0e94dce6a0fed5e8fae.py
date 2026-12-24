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
    rk = tl.arange(0, BK)

    m_mask = rm < M
    n_mask = rn < N

    x_ptrs = X + b * M * K + rm[:, None] * K + rk[None, :]
    y_ptrs = Y + b * K * N + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        bmat = tl.load(y_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, bmat)
        x_ptrs += BK
        y_ptrs += BK * N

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

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = min(_next_pow2(K), 64)
        if K < 16:
            BK = 16

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_square_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
