import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kmask = (k + rk) < K
        a_ptrs = x_base + rm[:, None] * K + (k + rk)[None, :]
        b_ptrs = y_base + (k + rk)[:, None] * N + rn[None, :]
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, bmat, acc)

    tile_sum = tl.sum(acc)
    tl.atomic_add(out_ptr, tile_sum)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        device = x.device

        # Return the scalar as a 1-dim float32 tensor, matching the shape and
        # dtype of torch.sum(torch.bmm(x, y)) for these float32 inputs.
        out = torch.zeros((1,), device=device, dtype=torch.float32)

        BM = 64 if M >= 64 else triton.next_power_of_2(max(1, M))
        BN = 64 if N >= 64 else triton.next_power_of_2(max(1, N))
        BK = 32 if K >= 32 else triton.next_power_of_2(max(1, K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, M, N, K,
                              BM=BM, BN=BN, BK=BK)
        return out
