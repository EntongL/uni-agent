import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, OUT,
                        B, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    xb = X + pid_b * M * K
    yb = Y + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x_mask = offs_m[:, None] < M
        k_mask = offs_k[None, :] < K
        a = tl.load(xb + offs_m[:, None] * K + offs_k[None, :],
                    mask=x_mask & k_mask, other=0.0)
        y_mask = offs_n[None, :] < N
        b = tl.load(yb + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask & y_mask, other=0.0)
        acc = tl.dot(a, b, acc)

    acc = acc * acc

    outb = OUT + pid_b * M * N
    res_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(outb + offs_m[:, None] * N + offs_n[None, :], acc, mask=res_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
