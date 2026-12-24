import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, Out,
                        M, N, K,
                        B,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    # grid = (cdiv(M, BM) * cdiv(N, BN), B)
    pid_mn = tl.program_id(0)
    pid_b = tl.program_id(1)

    grid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid_mn // grid_m
    pid_n = pid_mn % grid_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # base row pointers for this batch: X[b] (M,K), Y[b] (K,N)
    xb = X + pid_b.to(tl.int64) * M * K
    yb = Y + pid_b.to(tl.int64) * K * N

    x_ptrs = xb + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    y_ptrs = yb + offs_k[:, None].to(tl.int64) * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(y_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        y_ptrs += BLOCK_K * N

    acc = acc * acc  # square

    out_ptrs = Out + pid_b.to(tl.int64) * M * N \
        + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(x):
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = _next_pow2(min(128, M))
        BLOCK_N = _next_pow2(min(128, N))
        BLOCK_K = _next_pow2(min(64, K))

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), B)
        _bmm_square_kernel[grid](
            x, y, out,
            M, N, K,
            B,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
