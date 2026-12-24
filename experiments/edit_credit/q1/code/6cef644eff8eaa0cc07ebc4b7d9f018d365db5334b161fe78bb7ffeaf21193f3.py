import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, part_ptr,
    B, M,
    K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    x_base = x_ptr + (b * (M * K)).to(tl.int32)
    y_base = y_ptr + (b * (K * N)).to(tl.int32)

    for _ in range(0, K, BK):
        a = tl.load(x_base + rm[:, None] * K + rk[None, :])
        c = tl.load(y_base + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, c)

    # Each (b, m, n) tile owns exactly one output element (no overlap), so a
    # plain store into its own partition slot is race-free.
    slot = (b * M + pid_m * BM + tl.arange(0, BM)) * N + pid_n * BN + tl.arange(0, BN)
    part = tl.sum(acc)
    tl.store(part_ptr + slot, part)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        part = torch.zeros(B * M * N, device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, part, B, M, K=K, N=N, BM=BM, BN=BN, BK=BK)

        out = torch.empty(1, device=x.device, dtype=torch.float32)
        out[0] = part.sum()
        return out
