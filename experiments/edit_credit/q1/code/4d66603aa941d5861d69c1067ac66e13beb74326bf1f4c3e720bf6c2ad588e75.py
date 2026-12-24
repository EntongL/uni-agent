import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    batch = tl.program_id(0)
    a_ptr = A + batch * M * K
    b_ptr = B + batch * K * N
    c_ptr = C + batch * M * N
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_mask = offs_m[:, None] < M
    b_mask = offs_k[:, None] < K
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :], mask=a_mask, other=0.0)
    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :], mask=b_mask, other=0.0)
    result = tl.dot(a, b)
    result = result / 2.0
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=c_mask)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), device=x1.device, dtype=x1.dtype)
        BM = 16
        BN = 16
        BK = 16
        _bmm_div_kernel[(batch,)](x1, x2, out, M, N, K, BM, BN, BK)
        return out
