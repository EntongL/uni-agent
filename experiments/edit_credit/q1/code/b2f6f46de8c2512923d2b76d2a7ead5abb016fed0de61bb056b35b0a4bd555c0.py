import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # pid0 -> batch, pid1 -> M tile, pid2 -> N tile
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_base = x_ptr + pid_b * M * K
    y_base = y_ptr + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        mask_k = offs_k < K
        a = tl.load(x_base + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y_base + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    acc = acc * acc

    out_base = out_ptr + pid_b * M * N
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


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
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 32)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_square_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
