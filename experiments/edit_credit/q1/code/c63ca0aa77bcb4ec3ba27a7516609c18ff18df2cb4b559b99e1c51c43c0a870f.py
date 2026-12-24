import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_pow_kernel(a_ptr, b_ptr, out_ptr, M, N, K):
    pid = tl.program_id(0)
    # output is M x N; K is the reduction dim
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
        a = self.a
        b = self.b
        M, K = a.shape
        K2, N = b.shape
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        _matmul_pow_kernel[(1,)](a, b, out, M, N, K)
        return out
