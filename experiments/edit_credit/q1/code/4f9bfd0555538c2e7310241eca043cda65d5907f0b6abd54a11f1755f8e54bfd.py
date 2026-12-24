import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, OUT,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    M_T, N_T, K_T,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M_T
    mask_n = offs_n < N_T
    mask_k = offs_k < K_T

    x_base = X + pid_b * (M_T * K_T)
    y_base = Y + pid_b * (K_T * N_T)

    x_ptrs = x_base + offs_m[:, None] * K_T + offs_k[None, :]
    y_ptrs = y_base + offs_k[:, None] * N_T + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K_T, BK):
        a = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        b = tl.load(y_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        y_ptrs += BK

    acc = acc * acc

    out_base = OUT + pid_b * (M_T * N_T)
    out_ptrs = out_base + offs_m[:, None] * N_T + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=(mask_m[:, None] & mask_n[None, :]))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        if BK > 64:
            BK = 64

        grid = (M // BM + 1, N // BN + 1, B)
        _bmm_square_kernel[grid](x, y, out, BM=BM, BN=BN, BK=BK, M_T=M, N_T=N, K_T=K)
        return out
