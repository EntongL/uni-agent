import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_pow_kernel(a_ptr, b_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, K)
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
    result = tl.dot(a, b)
    result = result * result
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_a, shape_b):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(*shape_a))
        self.b = torch.nn.Parameter(torch.randn(*shape_b))

    def forward(self, x):
        M, K = self.a.shape
        N = self.b.shape[1]
        out = torch.empty((M, N), device=self.a.device, dtype=self.a.dtype)
        _matmul_pow_kernel[(1,)](self.a, self.b, out, M, N, K)
        return out
