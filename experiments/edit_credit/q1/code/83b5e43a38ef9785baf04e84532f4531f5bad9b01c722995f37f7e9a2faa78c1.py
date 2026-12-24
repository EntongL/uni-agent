import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                    B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_b = tl.program_id(0)

    xb = x_ptr + pid_b * (M * K)
    yb = y_ptr + pid_b * (K * N)

    acc = tl.zeros((BN,), dtype=tl.float32)
    for i in range(0, M, BM):
        i_off = i + tl.arange(0, BM)
        for k in range(0, K, BK):
            k_off = k + tl.arange(0, BK)
            x_ptr_tile = xb + i_off[:, None] * K + k_off[None, :]
            y_ptr_tile = yb + k_off[:, None] * N + tl.arange(0, BN)[None, :]
            x_t = tl.load(x_ptr_tile)
            y_t = tl.load(y_ptr_tile)
            prod = x_t * y_t
            acc += tl.sum(prod, 1)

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

        _bmm_sum_kernel[(B,)](x, y, inter, B, M, K, N, BM=BM, BK=BK, BN=BN)

        BLK = max(16, triton.next_power_of_2(B * N))
        _reduce_kernel[(1,)](inter, final, B, N, BLK=BLK)

        return final
