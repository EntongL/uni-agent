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

    xb = X + pid_b * M * K
    yb = Y + pid_b * K * N
    outb = OUT + pid_b * M * N

    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        # x tile: [BM, BK], y tile transposed: [BK, BN]
        x_tile = tl.load(xb + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask & k_mask[None, :], other=0.0)
        y_tile = tl.load(yb + offs_k[:, None] * N + offs_n[None, :],
                         mask=k_mask[:, None] & n_mask, other=0.0)
        acc += tl.sum(x_tile[:, :, None] * y_tile[None, :, :], axis=1)

    acc = acc * acc
    tl.store(outb + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask & n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
