import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x : [B, M, K], y : [B, K, N]; out[b,m,n] = ( sum_k x[b,m,k]*y[b,k,n] )^2
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N
    a_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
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
        _, Ky, N = y.shape
        K = min(K, Ky)
        N = M  # square-batch-matmul target: out = [B, M, M]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(_next_pow2(M), 128)
        BN = min(_next_pow2(N), 128)
        BK = min(_next_pow2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, M, K, N, BM=BM, BN=BN, BK=BK)
        return out
