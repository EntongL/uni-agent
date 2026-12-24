import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT,
                    B, M, K, N,
                    BLOCK_M: tl.constexpr,
                    BLOCK_K: tl.constexpr,
                    BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_base = X + b * M * K
    y_base = Y + b * K * N

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

        b_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]
        bb = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        acc += tl.dot(a, bb)

    acc_masked = tl.where(mask_m[:, None] & mask_n[None, :], acc, 0.0)
    partial = tl.sum(acc_masked)
    tl.atomic_add(OUT, partial)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        x = x.contiguous()
        y = y.contiguous()

        s = torch.zeros((), dtype=torch.float32, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        while BLOCK_K < K:
            BLOCK_K *= 2
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_sum_kernel[grid](x, y, s, B, M, K, N,
                              BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)

        return s


if __name__ == "__main__":
    torch.manual_seed(0)
    B, M, K = 2, 3, 4
    x = torch.randn(B, M, K)
    y = torch.randn(B, K, M)
    m = ModelNew()
    got = m(x, y)
    exp = torch.sum(torch.bmm(x, y))
    print(got.item(), exp.item())
    print(torch.allclose(got, exp, atol=1e-5))
