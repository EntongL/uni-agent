import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    b_ptrs = w_ptr + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = -acc
    c_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        N = w.shape[1]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_neg_kernel[grid](x, w, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
