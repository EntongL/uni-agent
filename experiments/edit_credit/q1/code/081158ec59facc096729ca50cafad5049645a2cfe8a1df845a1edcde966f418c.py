import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_partials(x_ptr, y_ptr, part_ptr,
                      B, M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program per (batch, M-tile).  Computes full K x N dot for that
    # (BM, N) tile, accumulates the per-element partial sums, and stores one
    # partial scalar per program into part_ptr.
    b = tl.program_id(0)
    mt = tl.program_id(1)

    offs_m = mt * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_base + offs_m[:, None] * K + offs_k[None, :])
        c = tl.load(y_base + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, c)

    tl.store(part_ptr + b * tl.num_programs(1) + mt, tl.sum(acc))


@triton.jit
def _finalize(part_ptr, out_ptr, B, P, BLOCK: tl.constexpr):
    # Reduces the B*P partial scalars into a single output scalar.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for i in range(0, B * P, BLOCK):
        total += tl.load(part_ptr + i + offs)
    tl.store(out_ptr, tl.sum(total))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        # Fully cover the M and N extents (pad to powers of two) so no element
        # is dropped.
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = min(triton.next_power_of_2(K), 64)

        Mp = (M + BM - 1) // BM

        part = torch.empty(B * Mp, device=x.device, dtype=torch.float32)
        out = torch.empty((), device=x.device, dtype=torch.float32)

        _bmm_sum_partials[(B, Mp)](x, y, part, B, M, K, N, BM=BM, BN=BN, BK=BK)

        BLOCK = triton.next_power_of_2(B * Mp)
        _finalize[(1,)](part, out, B, Mp, BLOCK=BLOCK)

        return out
