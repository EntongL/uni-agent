import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, M, N, K):
    pid_b = tl.program_id(0)
    a_ptr = X1 + pid_b * M * K
    b_ptr = X2 + pid_b * K * N
    c_ptr = Out + pid_b * M * N
    result = tl.zeros((M, N), dtype=X1.dtype)
    for k in range(0, K):
        a = tl.load(a_ptr + tl.arange(0, M) * K + k)
        b = tl.load(b_ptr + k * N + tl.arange(0, N))
        result += a[:, None] * b[None, :]
    tl.store(c_ptr + tl.arange(0, M) * N + tl.arange(0, N)[None, :], result * 0.5)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty(batch, M, N, device=x1.device, dtype=x1.dtype)
        _bmm_div_kernel[(batch,)](x1, x2, out, M, N, K)
        return out
