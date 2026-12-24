import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_2dy_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x : [B, M, K] contiguous (first dim = batch; K >= 4)
    # y : [K, N] contiguous 2D
    # out : [4, M, N];  out[b,m,n] = ( sum_{k=0}^{K-1} x[b,m,k] * y[k,n] )^2
    # x is consumed as 4 batch rows [B,K,M] = x[0],x[1],x[2],x[3].
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)  # 0..3

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # batch b of x-as-4rows[b,k,m] -> x[b*M*K + k*M + m]
    a_ptrs = x_ptr + pid_b * M * K + offs_k[None, :] * M + offs_m[:, None]
    b_ptrs = y_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * M
        b_ptrs += BK * N

    result = acc * acc

    out_base = out_ptr + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


def _next_pow2(x):
    x = max(1, int(x))
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[-1]
        out = torch.empty((4, M, N), device=x.device, dtype=x.dtype)

        BM = min(_next_pow2(M), 128)
        BN = min(_next_pow2(N), 128)
        BK = min(_next_pow2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), 4)
        _bmm_square_2dy_kernel[grid](x, y, out, B, M, K, N, BM=BM, BN=BN, BK=BK)
        return out
