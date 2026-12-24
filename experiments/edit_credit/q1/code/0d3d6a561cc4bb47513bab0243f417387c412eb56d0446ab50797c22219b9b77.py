import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                    B, M, K, N,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)

    xb = x_ptr + pid_b * (M * K)
    yb = y_ptr + pid_b * (K * N)

    ones_m = tl.full((BM,), 1.0, tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptrs = xb + tl.arange(0, BM)[:, None] * K + (k + tl.arange(0, BK))[None, :]
        b_ptrs = yb + (k + tl.arange(0, BK))[:, None] * N + tl.arange(0, BN)[None, :]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        p = tl.dot(a, b)  # [BM, BN] product of the bmm tile
        acc += tl.sum(p * ones_m[:, None], 0)  # fold row dim -> [BN]

    ob = out_ptr + pid_b * N
    tl.store(ob + tl.arange(0, BN), acc)


@triton.jit
def _reduce_kernel(out_ptr, final_ptr, B, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < (B * N)
    v = tl.load(out_ptr + offs, mask=mask)
    tl.store(final_ptr, tl.sum(v))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = max(16, triton.next_power_of_2(K))
        while BK > K:
            BK //= 2

        inter = torch.empty((B, N), device=x.device, dtype=torch.float32)
        final = torch.empty((), device=x.device, dtype=torch.float32)

        _bmm_sum_kernel[(B,)](x, y, inter, B, M, K, N, BM=BM, BN=BN, BK=BK)

        BLK = max(16, triton.next_power_of_2(B * N))
        _reduce_kernel[(1,)](inter, final, B, N, BLK=BLK)

        return final.to(x.dtype)
