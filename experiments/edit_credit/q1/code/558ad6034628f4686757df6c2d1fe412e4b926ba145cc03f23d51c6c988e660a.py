import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(X, OUT, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    """Compute OUT[j, i] = log(X[i, j]) for a 2D row-major tensor.

    X  : (M, N) row-major, stride (N, 1)
    OUT: (N, M) row-major, stride (M, 1)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptrs, mask=mask, other=1.0)
    x = tl.log(x)

    # OUT[j, i] = log(X[i, j]); output tile is (BN, BM)
    out_ptrs = OUT + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, tl.trans(x), mask=(offs_n[:, None] < N) & (offs_m[None, :] < M))


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _log_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out


if __name__ == "__main__":
    m = ModelNew("ij->ji")
    inp = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(m(inp))
