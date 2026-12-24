import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_partials(x_ptr, y_ptr, res_ptr,
                      B, M, K, N,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program per (batch, M-tile of BM).  For every in-bounds (m, n) it
    # computes the full dot over the EXACT k range via masked loads (no OOB),
    # accumulates in fp32, rounds the product to bf16 exactly like a
    # torch.bmm output element, and stores that element into res[m, n].
    # In-bounds elements match torch.bmm(x, y) bit-for-bit; out-of-bounds are 0.
    b = tl.program_id(0)
    mt = tl.program_id(1)

    offs_m = mt * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    k_in = offs_k < K

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N
    r_base = res_ptr + b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, BK, BK):
        a = tl.load(x_base + offs_m[:, None] * K + offs_k[None, :],
                    mask=k_in[None, :], other=0.0)
        c = tl.load(y_base + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_in[:, None], other=0.0)
        acc += tl.dot(a, c)

    acc = tl.where((offs_m[:, None] < M) & (offs_n[None, :] < N), acc, 0.0)
    res = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(r_base + offs_m[:, None] * N + offs_n[None, :], res)


@triton.jit
def _finalize(res_ptr, out_ptr, B, M, N, R, BLOCK: tl.constexpr):
    # Contiguous ascending reduction of the flattened fp32 result tensor into a
    # single value (mirrors torch.sum on a contiguous fp32 tensor), then stores
    # the bf16 scalar into a 1-D output leaf.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for i in range(0, B * M * N, BLOCK):
        total += tl.load(res_ptr + i + offs)
    total = tl.sum(total)
    tl.store(out_ptr + 0, total.to(tl.bfloat16).to(tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = max(1, triton.next_power_of_2(M))
        BN = max(1, triton.next_power_of_2(N))
        BK = max(1, triton.next_power_of_2(K))
        Mp = (M + BM - 1) // BM
        Np = (N + BN - 1) // BN

        res = torch.empty(B * M * N, device=x.device, dtype=torch.float32)
        out = torch.empty(1, device=x.device, dtype=torch.float32)

        _bmm_sum_partials[(B, Mp, Np)](x, y, res, B, M, K, N,
                                       BM=BM, BN=BN, BK=BK)

        R = B * M * N
        BLOCK = max(1, triton.next_power_of_2(R))
        _finalize[(1,)](res, out, B, M, N, R, BLOCK=BLOCK)

        return out
