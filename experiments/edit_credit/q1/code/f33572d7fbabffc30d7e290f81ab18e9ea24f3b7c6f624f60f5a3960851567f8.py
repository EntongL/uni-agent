import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, OUT, B, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=OUT.dtype)
    x1_ptr = X1 + batch * M * K
    x2_ptr = X2 + batch * K * N
    for k in range(0, K, BK):
        a = tl.load(x1_ptr + offs_m[:, None] * K + (k + offs_k)[None, :], mask=(offs_m[:, None] < M), other=0)
        b_mat = tl.load(x2_ptr + (k + offs_k)[:, None] * N + offs_n[None, :], mask=(offs_n[None, :] < N), other=0)
        acc += a @ b_mat
    result = acc / 2.0
    tl.store(OUT + batch * M * N + offs_m[:, None] * N + offs_n[None, :], result, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), dtype=x1.dtype, device=x1.device)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
        _bmm_div_kernel[grid](x1, x2, out, batch, M, N, K, BM, BN, BK)
        return out
