import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_pow_kernel(a_ptr, b_ptr, out_ptr, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_mask = offs_m < M
    b_mask = offs_n < N

    a_ptrs = a_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    b_ptrs = b_ptr + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=a_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=b_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    result = acc * acc

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=a_mask[:, None] & b_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, shape_a, shape_b):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(*shape_a))
        self.b = torch.nn.Parameter(torch.randn(*shape_b))

    def forward(self, x):
        a = self.a
        b = self.b
        M, K = a.shape
        N = b.shape[1]
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _matmul_pow_kernel[grid](a, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
