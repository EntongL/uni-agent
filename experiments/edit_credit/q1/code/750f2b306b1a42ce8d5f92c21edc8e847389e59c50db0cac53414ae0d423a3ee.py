import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_pow_kernel(A, B, C, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        # A tile: (BM, BK), B tile: (BK, BN); both fp32 -> full-precision product
        a = tl.load(A + rm[:, None] * K + rk[None, :])
        b = tl.load(B + rk[:, None] * N + rn[None, :])
        # elementwise product then fp32 sum over K  (no tl.dot / reduced precision)
        prod = a[:, :, None] * b[None, :, :]
        acc += tl.sum(prod, axis=1)

    c = acc * acc

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, c)


def _matmul_pow(a, b):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    def grid(meta):
        return (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))

    _matmul_pow_kernel[grid](a, b, c, M, N, K, BM=8, BN=8, BK=4)
    return c


class ModelNew(torch.nn.Module):
    def __init__(self, shape_a, shape_b):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(*shape_a))
        self.b = torch.nn.Parameter(torch.randn(*shape_b))

    def forward(self, x):
        return _matmul_pow(self.a, self.b)
