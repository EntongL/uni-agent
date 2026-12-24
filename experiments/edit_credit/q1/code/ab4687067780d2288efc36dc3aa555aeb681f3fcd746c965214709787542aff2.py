import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, C, M, N, K):
    # each program handles one batch element
    batch = tl.program_id(0)
    a_ptr = A + batch * M * K
    b_ptr = B + batch * K * N
    c_ptr = C + batch * M * N
    # M, N, K are small; load full matrices
    offs_m = tl.arange(0, M)
    offs_k = tl.arange(0, K)
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
    offs_n = tl.arange(0, N)
    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
    result = tl.dot(a, b)
    result = result / 2.0
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], result)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), device=x1.device, dtype=x1.dtype)
        _bmm_div_kernel[(batch,)](x1, x2, out, M, N, K)
        return out
